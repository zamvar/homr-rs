// SPDX-License-Identifier: AGPL-3.0-only

use crate::Result;
use roxmltree::{Document, Node, ParsingOptions};
use std::{collections::BTreeMap, path::Path, process::Command};

#[derive(Clone, Copy)]
pub struct StaffBand {
    pub left: f64,
    pub right: f64,
    pub top: f64,
    pub bottom: f64,
}

struct Word {
    text: String,
    x: f64,
    top: f64,
}

pub struct TextPage(Vec<Word>);

pub fn read_pdf(pdf: &Path) -> Result<Vec<TextPage>> {
    let output = Command::new("pdftotext")
        .args(["-cropbox", "-bbox-layout", "-enc", "UTF-8"])
        .arg(pdf)
        .arg("-")
        .output()?;
    if !output.status.success() {
        return Err("pdftotext could not read the PDF text layer".into());
    }
    parse_bbox(&String::from_utf8(output.stdout)?)
}

fn parse_bbox(xml: &str) -> Result<Vec<TextPage>> {
    let doc = parse(xml)?;
    fn attr(node: Node<'_, '_>, name: &str) -> Option<f64> {
        node.attribute(name)?
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
    }
    Ok(doc
        .descendants()
        .filter(|node| node.has_tag_name("page"))
        .map(|page| {
            let width = attr(page, "width").filter(|v| *v > 0.0);
            let height = attr(page, "height").filter(|v| *v > 0.0);
            TextPage(
                page.descendants()
                    .filter(|node| node.has_tag_name("word"))
                    .filter_map(|node| {
                        let text = node.text()?.trim();
                        if !text.chars().any(char::is_alphabetic) {
                            return None;
                        }
                        let x = (attr(node, "xMin")? + attr(node, "xMax")?) / (2.0 * width?);
                        let top = attr(node, "yMin")? / height?;
                        if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&top) {
                            return None;
                        }
                        Some(Word {
                            text: text.to_owned(),
                            x,
                            top,
                        })
                    })
                    .collect(),
            )
        })
        .collect())
}

fn parse(xml: &str) -> Result<Document<'_>> {
    Ok(Document::parse_with_options(
        xml,
        ParsingOptions {
            allow_dtd: true,
            ..ParsingOptions::default()
        },
    )?)
}

fn position(note: Node<'_, '_>) -> Option<(f64, f64)> {
    let comment = note.children().find_map(|child| {
        child
            .is_comment()
            .then(|| child.text()?.trim().strip_prefix("imgpos:"))
            .flatten()
    })?;
    let (x, y) = comment.split_once(',')?;
    Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Insert lyrics into the original XML without reserializing any note or rhythm data.
pub fn add_lyrics(
    xml: &str,
    text: &TextPage,
    bands: &[StaffBand],
    width: f64,
    height: f64,
) -> Result<String> {
    let doc = parse(xml)?;
    let notes: Vec<_> = doc
        .descendants()
        .filter(|node| node.has_tag_name("note"))
        .filter_map(|note| {
            if note.children().any(|child| {
                child.has_tag_name("rest")
                    || child.has_tag_name("chord")
                    || child.has_tag_name("grace")
                    || child.has_tag_name("lyric")
            }) {
                return None;
            }
            let (x, y) = position(note)?;
            let end = note.range().end.checked_sub("</note>".len())?;
            (xml.get(end..note.range().end)? == "</note>").then_some((end, x / width, y / height))
        })
        .collect();

    let mut candidates = vec![Vec::new(); bands.len()];
    for word in &text.0 {
        let closest = bands
            .iter()
            .enumerate()
            .filter(|(_, staff)| (staff.left..=staff.right).contains(&word.x))
            .filter(|(_, staff)| staff.bottom < word.top)
            .max_by(|(_, a), (_, b)| a.bottom.total_cmp(&b.bottom));
        let Some((index, staff)) = closest else {
            continue;
        };
        let gap = staff.bottom - staff.top;
        if gap > 0.0 && word.top - staff.bottom <= 1.5 * gap {
            candidates[index].push(word);
        }
    }

    let mut inserts = BTreeMap::<usize, String>::new();
    for (staff, mut words) in bands.iter().zip(candidates) {
        let gap = staff.bottom - staff.top;
        words.sort_by(|a, b| a.top.total_cmp(&b.top).then_with(|| a.x.total_cmp(&b.x)));
        let mut lines: Vec<Vec<&Word>> = Vec::new();
        for word in words {
            if let Some(line) = lines
                .last_mut()
                .filter(|line| word.top - line[0].top <= gap * 0.2)
            {
                line.push(word);
            } else {
                lines.push(vec![word]);
            }
        }
        for (verse, line) in lines.iter().enumerate() {
            let mut matches = BTreeMap::<usize, Vec<&Word>>::new();
            for word in line {
                let mut nearby: Vec<_> = notes
                    .iter()
                    .filter(|(_, x, y)| {
                        (staff.left..=staff.right).contains(x)
                            && (staff.top - 0.25 * gap..=staff.bottom + 0.25 * gap).contains(y)
                    })
                    .map(|(end, x, _)| (*end, (x - word.x).abs()))
                    .filter(|(_, distance)| *distance <= gap * 0.5)
                    .collect();
                nearby.sort_by(|a, b| a.1.total_cmp(&b.1));
                if let Some(&(end, distance)) = nearby.first() {
                    if nearby
                        .get(1)
                        .is_none_or(|other| other.1 - distance > gap * 0.12)
                    {
                        matches.entry(end).or_default().push(word);
                    }
                }
            }
            for (end, words) in matches {
                if let [word] = words.as_slice() {
                    let text = escape(&word.text);
                    let verse = verse + 1;
                    inserts.entry(end).or_default().push_str(&format!(
                        "<lyric number=\"{verse}\"><text>{text}</text></lyric>"
                    ));
                }
            }
        }
    }
    let mut enriched = xml.to_owned();
    for (offset, lyric) in inserts.into_iter().rev() {
        enriched.insert_str(offset, &lyric);
    }
    Ok(enriched)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inserts_aligned_lyrics_without_changing_existing_xml() {
        let note = "<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><!-- imgpos: 200, 110 --></note>";
        let xml = format!("<score-partwise>{note}</score-partwise>");
        let pages = parse_bbox(
            r#"<html><page width="500" height="500">
          <word xMin="185" xMax="215" yMin="145">Sing &amp; shine</word>
          <word xMin="185" xMax="215" yMin="40">Title</word>
        </page></html>"#,
        )
        .unwrap();
        let band = StaffBand {
            left: 0.1,
            right: 0.9,
            top: 0.18,
            bottom: 0.26,
        };
        let lyric = r#"<lyric number="1"><text>Sing &amp; shine</text></lyric>"#;
        let exported = add_lyrics(&xml, &pages[0], &[band], 500.0, 500.0).unwrap();
        assert_eq!(exported, xml.replace("</note>", &format!("{lyric}</note>")));
        assert_eq!(exported.replace(lyric, ""), xml);
        assert_eq!(
            crate::notes_from_xml(&exported, 500.0, 500.0).unwrap(),
            crate::notes_from_xml(&xml, 500.0, 500.0).unwrap(),
        );
    }

    #[test]
    fn leaves_ambiguous_voices_and_missing_text_alone() {
        let xml = "<score-partwise><note><!-- imgpos: 200, 110 --></note><note><!-- imgpos: 200, 120 --></note></score-partwise>";
        let pages = parse_bbox(r#"<html><page width="500" height="500"><word xMin="185" xMax="215" yMin="145">Sing</word></page></html>"#).unwrap();
        let band = StaffBand {
            left: 0.1,
            right: 0.9,
            top: 0.18,
            bottom: 0.26,
        };
        assert_eq!(
            add_lyrics(xml, &pages[0], &[band], 500.0, 500.0).unwrap(),
            xml
        );
        assert_eq!(
            add_lyrics(xml, &TextPage(vec![]), &[band], 500.0, 500.0).unwrap(),
            xml
        );
    }
}
