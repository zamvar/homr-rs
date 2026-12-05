// SPDX-License-Identifier: AGPL-3.0-only

mod lyrics;

use homr_rs::{
    decoder::Decoder,
    encoder::Encoder,
    musicxml::generate_xml,
    page::{analyse_page, PageMasks},
    preprocess::{
        autocrop, bgr_to_gray, clahe, masks, merge_tiles, postprocess, resize_image, tile_input,
        tile_origins, Bgr,
    },
    score::{parse_staffs_with, symbol_center, PageMapping},
    segnet::Segnet,
    staff::Staff,
    staff_image::{prepare_staff, to_model_input},
    systems::repair_systems,
    tokens::{is_lower, Symbol, Vocab},
    warp::Gray,
};
use roxmltree::{Document, Node, ParsingOptions};
use serde_json::{json, Value};
use std::{
    env,
    error::Error,
    fs,
    path::Path,
    process::Command,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex,
    },
    thread,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Models {
    segmentation: Segnet,
    encoder: Encoder,
    decoder: Decoder,
    vocabulary: Vocab,
}

impl Models {
    fn read_page(
        &self,
        path: &Path,
        lyric_export: Option<(&lyrics::TextPage, &Path)>,
    ) -> Result<Vec<Value>> {
        let image = image::open(path)?.into_rgb8();
        let (width, height) = image.dimensions();
        let mut pixels = image.into_raw();
        for pixel in pixels.chunks_exact_mut(3) {
            pixel.swap(0, 2);
        }
        let (cropped, (left, top)) = autocrop(&Bgr {
            h: height as usize,
            w: width as usize,
            data: pixels,
        });
        let mut gray = clahe(&bgr_to_gray(&resize_image(&cropped)));
        let (h, w) = (gray.h, gray.w);
        let tiles = tile_origins(h, w)
            .into_iter()
            .map(|(y, x)| self.segmentation.classes(&tile_input(&gray, y, x)))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let masks = postprocess(masks(&merge_tiles(&tiles, h, w), h, w), &mut gray);
        let staffs = match analyse_page(&PageMasks {
            h,
            w,
            notehead: &masks.notehead,
            symbols: &masks.symbols,
            staff: &masks.staff,
            clefs_keys: &masks.clefs_keys,
            stem_rests: &masks.stems_rest,
        }) {
            Ok(staffs) => staffs,
            Err(err)
                if err.contains("No staffs found")
                    || err.contains("No noteheads or clefs found") =>
            {
                return Ok(Vec::new());
            }
            Err(err) => return Err(err.into()),
        };
        if staffs.is_empty() {
            return Ok(Vec::new());
        }

        let mapping = PageMapping {
            cropped: (cropped.h, cropped.w),
            preprocessed: (h, w),
            crop: (left as f64, top as f64),
        };
        let xml = page_xml_snapped(&staffs, &gray, &masks.notehead, &mapping, &mut |canvas| {
            let context = self.encoder.encode(&to_model_input(canvas))?;
            let steps = self.decoder.generate(&context)?;
            Ok(steps
                .iter()
                .filter_map(|step| step.symbol(&self.vocabulary))
                .collect())
        })?;
        let notes = notes_from_xml(&xml, width.into(), height.into())?;
        if let Some((text, destination)) = lyric_export {
            let bands: Vec<_> = staffs
                .iter()
                .flat_map(|group| &group.staffs)
                .flat_map(|staff| match &staff.halves {
                    Some(halves) => vec![&halves.0, &halves.1],
                    None => vec![staff],
                })
                .filter_map(|staff| {
                    let (top, bottom) = staff_lines_at(staff, (staff.min_x + staff.max_x) / 2.0)?;
                    let (left, top) = mapping.apply((staff.min_x, top));
                    let (right, bottom) = mapping.apply((staff.max_x, bottom));
                    Some(lyrics::StaffBand {
                        left: left / f64::from(width),
                        right: right / f64::from(width),
                        top: top / f64::from(height),
                        bottom: bottom / f64::from(height),
                    })
                })
                .collect();
            let export = lyrics::add_lyrics(&xml, text, &bands, width.into(), height.into())
                .and_then(|enriched| Ok(fs::write(destination, enriched)?));
            if let Err(error) = export {
                eprintln!(
                    "Could not export MusicXML to {}: {error}",
                    destination.display()
                );
            }
        }
        Ok(notes)
    }
}

fn parse_clef(rhythm: &str) -> Option<(char, i32)> {
    let rest = rhythm.strip_prefix("clef_")?;
    let mut chars = rest.chars();
    let sign = chars.next()?;
    let line = chars.next()?.to_digit(10)? as i32;
    if matches!(sign, 'G' | 'F' | 'C') && (1..=5).contains(&line) {
        Some((sign, line))
    } else {
        None
    }
}

fn parse_diatonic(pitch: &str) -> Option<i32> {
    let mut chars = pitch.chars();
    let step = match chars.next()? {
        'C' => 0,
        'D' => 1,
        'E' => 2,
        'F' => 3,
        'G' => 4,
        'A' => 5,
        'B' => 6,
        _ => return None,
    };
    let octave: i32 = chars.as_str().parse().ok()?;
    Some(octave * 7 + step)
}

fn staff_lines_at(staff: &Staff, x: f64) -> Option<(f64, f64)> {
    let grid = &staff.grid;
    if grid.is_empty() {
        return None;
    }
    let bounds = |y: &[f64]| -> Option<(f64, f64)> {
        if y.len() < 5 {
            return None;
        }
        Some((y[0], y[4]))
    };
    if x <= grid[0].x {
        return bounds(&grid[0].y);
    }
    if x >= grid[grid.len() - 1].x {
        return bounds(&grid[grid.len() - 1].y);
    }
    let idx = grid.partition_point(|p| p.x < x);
    if idx == 0 {
        return bounds(&grid[0].y);
    }
    let left = &grid[idx - 1];
    let right = &grid[idx];
    let (ly0, ly4) = bounds(&left.y)?;
    let (ry0, ry4) = bounds(&right.y)?;
    let span = right.x - left.x;
    if span <= 1e-6 {
        return Some((ly0, ly4));
    }
    let t = ((x - left.x) / span).clamp(0.0, 1.0);
    Some((ly0 + (ry0 - ly0) * t, ly4 + (ry4 - ly4) * t))
}

fn snap_y_to_staff_line(
    staff: &Staff,
    grand: bool,
    lower: bool,
    x_pre: f64,
    y_pre: f64,
    clef: (char, i32),
    pitch: &str,
) -> Option<(f64, f64)> {
    let (y0, y4) = if grand {
        if let Some(halves) = &staff.halves {
            let (upper_s, lower_s) = if halves.0.min_y <= halves.1.min_y {
                (&halves.0, &halves.1)
            } else {
                (&halves.1, &halves.0)
            };
            staff_lines_at(if lower { lower_s } else { upper_s }, x_pre)?
        } else {
            return None;
        }
    } else {
        staff_lines_at(staff, x_pre)?
    };

    let spacing = (y4 - y0) / 4.0;
    if spacing <= 1.0 {
        return None;
    }
    let ref_diatonic = match clef.0 {
        'G' => 4 * 7 + 4, // G4
        'F' => 3 * 7 + 3, // F3
        'C' => 4 * 7,     // C4
        _ => return None,
    };
    let bottom_line_diatonic = ref_diatonic - 2 * (clef.1 - 1);
    let note_diatonic = parse_diatonic(pitch)?;
    let y_exact = y4 - (note_diatonic - bottom_line_diatonic) as f64 * (spacing / 2.0);
    if (y_exact - y_pre).abs() <= 12.0 * spacing {
        Some((y_exact, spacing))
    } else {
        None
    }
}

fn snap_x_to_notehead(
    notehead: &[u8],
    w: usize,
    h: usize,
    x_pre: f64,
    y_pre: f64,
    spacing: f64,
) -> Option<f64> {
    if w == 0 || h == 0 || notehead.len() < w * h {
        return None;
    }
    let y0 = (y_pre - 0.25 * spacing).round().clamp(0.0, (h - 1) as f64) as usize;
    let y1 = (y_pre + 0.25 * spacing).round().clamp(0.0, (h - 1) as f64) as usize;
    let x0 = (x_pre - 1.8 * spacing).round().clamp(0.0, (w - 1) as f64) as usize;
    let x1 = (x_pre + 1.8 * spacing).round().clamp(0.0, (w - 1) as f64) as usize;
    if x1 <= x0 || y1 < y0 {
        return None;
    }

    let cols: Vec<usize> = (x0..=x1)
        .map(|x| {
            (y0..=y1)
                .filter(|&y| notehead[y * w + x] != 0)
                .count()
        })
        .collect();

    let mut best: Option<(f64, f64)> = None; // (distance, centroid_x)
    let mut i = 0;
    while i < cols.len() {
        if cols[i] == 0 {
            i += 1;
            continue;
        }
        let start = i;
        let mut mass = 0usize;
        let mut weighted = 0.0f64;
        while i < cols.len() && cols[i] > 0 {
            mass += cols[i];
            weighted += cols[i] as f64 * (x0 + i) as f64;
            i += 1;
        }
        let run_len = i - start;
        if run_len >= 2 && mass >= 4 {
            let cx = weighted / mass as f64;
            let dist = (cx - x_pre).abs();
            if best.is_none_or(|(best_d, _)| dist < best_d) {
                best = Some((dist, cx));
            }
        }
    }
    best.map(|(_, cx)| cx)
}

fn page_xml_snapped(
    multi: &[homr_rs::braces::MultiStaff],
    image: &Gray,
    notehead_mask: &[u8],
    page: &PageMapping,
    predict: &mut dyn FnMut(&Gray) -> std::result::Result<Vec<Symbol>, String>,
) -> std::result::Result<String, String> {
    let multi = repair_systems(multi.to_vec())?;
    let voices = parse_staffs_with(multi, &mut |_, staff, grand, regions| {
        let prepared = prepare_staff(staff, image, regions)?;
        let mut result: Vec<Symbol> = predict(&prepared.canvas)?;
        if !grand {
            result.retain(|s| !is_lower(&s.position));
        }
        let mut clef_upper: Option<(char, i32)> = None;
        let mut clef_lower: Option<(char, i32)> = None;
        for s in &mut result {
            let lower = grand && is_lower(&s.position);
            if let Some(clef) = parse_clef(&s.rhythm) {
                if lower {
                    clef_lower = Some(clef);
                } else {
                    clef_upper = Some(clef);
                }
            }
            if let Some(c) = symbol_center(s) {
                let mut p_pre = prepared.mapping.to_page(c);
                let active_clef = if lower { clef_lower } else { clef_upper };
                if let Some(clef) = active_clef {
                    if let Some((y_snapped, spacing)) =
                        snap_y_to_staff_line(staff, grand, lower, p_pre.0, p_pre.1, clef, &s.pitch)
                    {
                        p_pre.1 = y_snapped;
                        if let Some(x_snapped) = snap_x_to_notehead(
                            notehead_mask,
                            image.w,
                            image.h,
                            p_pre.0,
                            p_pre.1,
                            spacing,
                        ) {
                            p_pre.0 = x_snapped;
                        }
                    }
                }
                s.image_coordinates = Some(page.apply(p_pre));
            }
        }
        Ok(result)
    })?;
    generate_xml(&voices, "")
}

fn field<'a, 'input: 'a>(node: Node<'a, 'input>, name: &str) -> Option<&'a str> {
    node.children()
        .find(|child| child.has_tag_name(name))
        .and_then(|child| child.text())
}

struct NoteEntry {
    x: f64,
    y: f64,
    midi: i32,
    pitch: String,
    voice: u32,
}

fn dedupe_unisons(entries: Vec<NoteEntry>) -> Vec<NoteEntry> {
    let mut kept: Vec<NoteEntry> = Vec::with_capacity(entries.len());
    for entry in entries {
        if let Some(existing) = kept.iter_mut().find(|other| {
            other.midi == entry.midi
                && (other.x - entry.x).abs() < 0.015
                && (other.y - entry.y).abs() < 0.012
        }) {
            existing.x = (existing.x + entry.x) * 0.5;
            existing.y = (existing.y + entry.y) * 0.5;
            existing.voice = existing.voice.min(entry.voice);
        } else {
            kept.push(entry);
        }
    }
    kept
}

fn notes_from_xml(xml: &str, width: f64, height: f64) -> Result<Vec<Value>> {
    let doc = Document::parse_with_options(
        xml,
        ParsingOptions {
            allow_dtd: true,
            ..ParsingOptions::default()
        },
    )?;
    let entries: Vec<NoteEntry> = doc
        .descendants()
        .filter(|node| node.has_tag_name("note"))
        .filter_map(|note| {
            let pitch = note.children().find(|child| child.has_tag_name("pitch"))?;
            let step = field(pitch, "step")?;
            let chromatic = match step {
                "C" => 0,
                "D" => 2,
                "E" => 4,
                "F" => 5,
                "G" => 7,
                "A" => 9,
                "B" => 11,
                _ => return None,
            };
            let octave: i32 = field(pitch, "octave")?.parse().ok()?;
            let alter: i32 = field(pitch, "alter").unwrap_or("0").parse().ok()?;
            let midi = (octave + 1) * 12 + chromatic + alter;
            let position = note.children().find_map(|child| {
                child
                    .is_comment()
                    .then(|| child.text()?.trim().strip_prefix("imgpos:"))
                    .flatten()
            })?;
            let (x, y) = position.split_once(',')?;
            let x = x.trim().parse::<f64>().ok()? / width;
            let y = y.trim().parse::<f64>().ok()? / height;
            if !(0.0..=1.0).contains(&x)
                || !(0.0..=1.0).contains(&y)
                || !(0..=127).contains(&midi)
            {
                return None;
            }
            let accidental = if alter < 0 {
                "b".repeat(alter.unsigned_abs() as usize)
            } else {
                "#".repeat(alter as usize)
            };
            Some(NoteEntry {
                x,
                y,
                midi,
                pitch: format!("{step}{accidental}{octave}"),
                voice: field(note, "voice")
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(1),
            })
        })
        .collect();
    Ok(dedupe_unisons(entries)
        .into_iter()
        .map(|n| {
            json!({
                "x": n.x,
                "y": n.y,
                "midi": n.midi,
                "pitch": n.pitch,
                "voice": n.voice
            })
        })
        .collect())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (pdf, segmentation, encoder, decoder, lyrics_dir) = match args.as_slice() {
        [pdf, segmentation, encoder, decoder] => (pdf, segmentation, encoder, decoder, None),
        [pdf, segmentation, encoder, decoder, flag, dir] if flag == "--lyrics-dir" => {
            (pdf, segmentation, encoder, decoder, Some(Path::new(dir)))
        }
        _ => return Err("Usage: cantica-homr SCORE.pdf SEGNET.onnx ENCODER.onnx DECODER.onnx [--lyrics-dir DIR]".into()),
    };
    let models = Models {
        segmentation: Segnet::from_onnx(&fs::read(segmentation)?)?,
        encoder: Encoder::from_onnx(&fs::read(encoder)?)?,
        decoder: Decoder::from_onnx(&fs::read(decoder)?)?,
        vocabulary: Vocab::default(),
    };

    let pdf_path = fs::canonicalize(pdf)?;
    let rasterize = |dir: &Path, scale_to: Option<&str>| -> Result<Vec<fs::DirEntry>> {
        let mut cmd = Command::new("pdftoppm");
        if let Some(max_px) = scale_to {
            cmd.args(["-scale-to", max_px]);
        } else {
            cmd.args(["-r", "150"]);
        }
        let status = cmd
            .args(["-cropbox", "-png"])
            .arg(&pdf_path)
            .arg(dir.join("page"))
            .status()?;
        if !status.success() {
            return Err("pdftoppm could not rasterize the score".into());
        }
        let mut files = fs::read_dir(dir)?.collect::<std::io::Result<Vec<_>>>()?;
        files.sort_by_key(|entry| entry.file_name());
        Ok(files)
    };

    let mut dir = tempfile::tempdir()?;
    let mut files = rasterize(dir.path(), None)?;
    if files.is_empty() {
        return Err("PDF has no rasterized pages".into());
    }
    let has_oversized = files.iter().any(|entry| {
        image::image_dimensions(entry.path())
            .map(|(w, h)| w.max(h) > 4000)
            .unwrap_or(false)
    });
    if has_oversized {
        eprintln!("Oversized page detected at 150 DPI; re-rasterizing with -scale-to 2600");
        dir = tempfile::tempdir()?;
        files = rasterize(dir.path(), Some("2600"))?;
        if files.is_empty() {
            return Err("PDF has no rasterized pages".into());
        }
    }
    let total = files.len();
    let lyric_export = lyrics_dir.and_then(|directory| {
        match lyrics::read_pdf(&pdf_path).and_then(|pages| {
            if pages.len() != total {
                return Err("PDF text page count does not match rasterized page count".into());
            }
            fs::create_dir_all(directory)?;
            Ok((directory, pages))
        }) {
            Ok(export) => Some(export),
            Err(error) => {
                eprintln!("Could not prepare MusicXML lyric export: {error}");
                None
            }
        }
    });
    let workers = env::var("HOMR_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(4)
        .min(total);
    eprintln!("Processing {total} page(s) using {workers} worker thread(s)");

    let next_index = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let results: Mutex<Vec<Option<Value>>> = Mutex::new(vec![None; total]);
    let first_error: Mutex<Option<String>> = Mutex::new(None);
    let models_ref = &models;
    let files_ref = &files;

    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                if failed.load(Ordering::Relaxed) {
                    break;
                }
                let index = next_index.fetch_add(1, Ordering::Relaxed);
                if index >= total {
                    break;
                }
                let started = Instant::now();
                let destination = lyric_export.as_ref().map(|(dir, pages)| {
                    (
                        &pages[index],
                        dir.join(format!("page-{}.musicxml", index + 1)),
                    )
                });
                match models_ref.read_page(
                    &files_ref[index].path(),
                    destination
                        .as_ref()
                        .map(|(text, path)| (*text, path.as_path())),
                ) {
                    Ok(notes) => {
                        eprintln!(
                            "Page {}/{total} done ({} notes, {:.1}s)",
                            index + 1,
                            notes.len(),
                            started.elapsed().as_secs_f64()
                        );
                        results.lock().unwrap()[index] =
                            Some(json!({ "pageIndex": index, "notes": notes }));
                    }
                    Err(error) => {
                        failed.store(true, Ordering::Relaxed);
                        let mut slot = first_error.lock().unwrap();
                        if slot.is_none() {
                            *slot = Some(format!("Page {}: {error}", index + 1));
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Some(err) = first_error.into_inner().unwrap() {
        return Err(err.into());
    }
    let pages: Vec<Value> = results
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|slot| slot.expect("all pages processed"))
        .collect();
    println!("{}", json!({ "pages": pages }));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_pitched_notes_from_raster_pixels_to_viewer_coordinates() {
        let xml = r#"<score-partwise>
          <part><measure>
            <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch>
              <voice>2</voice><!-- imgpos: 300, 600 --></note>
            <note><rest/><!-- imgpos: 300, 650 --></note>
            <note><pitch><step>C</step><octave>4</octave></pitch></note>
          </measure></part>
        </score-partwise>"#;
        assert_eq!(
            notes_from_xml(xml, 1200.0, 1600.0).unwrap(),
            vec![json!({"x": 0.25, "y": 0.375, "midi": 66, "pitch": "F#4", "voice": 2})]
        );
    }

    #[test]
    fn snaps_y_to_exact_staff_line_and_space() {
        let staff = Staff::from_grid(vec![
            homr_rs::staff::StaffPoint {
                x: 100.0,
                y: vec![200.0, 210.0, 220.0, 230.0, 240.0],
                angle: 0.0,
            },
            homr_rs::staff::StaffPoint {
                x: 500.0,
                y: vec![200.0, 210.0, 220.0, 230.0, 240.0],
                angle: 0.0,
            },
        ])
        .unwrap();
        // Bass clef F4: top line (y=200) is A3, space above is B3 (y=195), 4th space is G3 (y=205)
        assert_eq!(
            snap_y_to_staff_line(&staff, false, false, 250.0, 215.0, ('F', 4), "B3"),
            Some((195.0, 10.0))
        );
        assert_eq!(
            snap_y_to_staff_line(&staff, false, false, 250.0, 225.0, ('F', 4), "G3"),
            Some((205.0, 10.0))
        );
        // Treble clef G2: bottom line (y=240) is E4, top line (y=200) is F5
        assert_eq!(
            snap_y_to_staff_line(&staff, false, false, 250.0, 238.0, ('G', 2), "E4"),
            Some((240.0, 10.0))
        );
        assert_eq!(
            snap_y_to_staff_line(&staff, false, false, 250.0, 198.0, ('G', 2), "F5"),
            Some((200.0, 10.0))
        );
    }

    #[test]
    fn snaps_x_to_nearest_notehead_blob() {
        let (w, h) = (100, 40);
        let mut mask = vec![0u8; w * h];
        // Notehead centered at x=50, y=20 (columns 48..=52, rows 18..=22)
        for y in 18..=22 {
            for x in 48..=52 {
                mask[y * w + x] = 1;
            }
        }
        let snapped = snap_x_to_notehead(&mask, w, h, 44.0, 20.0, 10.0).unwrap();
        assert!((snapped - 50.0).abs() < 1e-6);
    }

    #[test]
    fn deduplicates_unison_notes_on_same_notehead() {
        let xml = r#"<score-partwise>
          <part><measure>
            <note><pitch><step>B</step><octave>3</octave></pitch>
              <voice>6</voice><!-- imgpos: 245, 1170 --></note>
            <note><pitch><step>B</step><octave>3</octave></pitch>
              <voice>5</voice><!-- imgpos: 247, 1170 --></note>
          </measure></part>
        </score-partwise>"#;
        let notes = notes_from_xml(xml, 1200.0, 1600.0).unwrap();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0]["voice"], 5);
        assert_eq!(notes[0]["pitch"], "B3");
    }
}
