// SPDX-License-Identifier: AGPL-3.0-only

use homr_rs::{
    decoder::Decoder,
    encoder::Encoder,
    page::{analyse_page, PageMasks},
    preprocess::{
        autocrop, bgr_to_gray, clahe, masks, merge_tiles, postprocess, resize_image, tile_input,
        tile_origins, Bgr,
    },
    score::{page_xml, PageMapping},
    segnet::Segnet,
    staff_image::to_model_input,
    tokens::Vocab,
};
use roxmltree::{Document, Node, ParsingOptions};
use serde_json::{json, Value};
use std::{env, error::Error, fs, path::Path, process::Command};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Models {
    segmentation: Segnet,
    encoder: Encoder,
    decoder: Decoder,
    vocabulary: Vocab,
}

impl Models {
    fn read_page(&self, path: &Path) -> Result<Vec<Value>> {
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
        let staffs = analyse_page(&PageMasks {
            h,
            w,
            notehead: &masks.notehead,
            symbols: &masks.symbols,
            staff: &masks.staff,
            clefs_keys: &masks.clefs_keys,
            stem_rests: &masks.stems_rest,
        })?;
        if staffs.is_empty() {
            return Ok(Vec::new());
        }

        let mapping = PageMapping {
            cropped: (cropped.h, cropped.w),
            preprocessed: (h, w),
            crop: (left as f64, top as f64),
        };
        let xml = page_xml(&staffs, &gray, &mapping, &mut |canvas| {
            let context = self.encoder.encode(&to_model_input(canvas))?;
            let steps = self.decoder.generate(&context)?;
            Ok(steps
                .iter()
                .filter_map(|step| step.symbol(&self.vocabulary))
                .collect())
        })?;
        notes_from_xml(&xml, width.into(), height.into())
    }
}

fn field<'a, 'input: 'a>(node: Node<'a, 'input>, name: &str) -> Option<&'a str> {
    node.children()
        .find(|child| child.has_tag_name(name))
        .and_then(|child| child.text())
}

fn notes_from_xml(xml: &str, width: f64, height: f64) -> Result<Vec<Value>> {
    let doc = Document::parse_with_options(
        xml,
        ParsingOptions {
            allow_dtd: true,
            ..ParsingOptions::default()
        },
    )?;
    Ok(doc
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
            Some(json!({
                "x": x,
                "y": y,
                "midi": midi,
                "pitch": format!("{step}{accidental}{octave}"),
                "voice": field(note, "voice").and_then(|v| v.parse::<u32>().ok()).unwrap_or(1)
            }))
        })
        .collect())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [pdf, segmentation, encoder, decoder] = args.as_slice() else {
        return Err("Usage: cantica-homr SCORE.pdf SEGNET.onnx ENCODER.onnx DECODER.onnx".into());
    };
    let models = Models {
        segmentation: Segnet::from_onnx(&fs::read(segmentation)?)?,
        encoder: Encoder::from_onnx(&fs::read(encoder)?)?,
        decoder: Decoder::from_onnx(&fs::read(decoder)?)?,
        vocabulary: Vocab::default(),
    };

    let dir = tempfile::tempdir()?;
    let status = Command::new("pdftoppm")
        .args(["-r", "150", "-cropbox", "-png"])
        .arg(fs::canonicalize(pdf)?)
        .arg(dir.path().join("page"))
        .status()?;
    if !status.success() {
        return Err("pdftoppm could not rasterize the score".into());
    }

    let mut files = fs::read_dir(dir.path())?.collect::<std::io::Result<Vec<_>>>()?;
    files.sort_by_key(|entry| entry.file_name());
    if files.is_empty() {
        return Err("PDF has no rasterized pages".into());
    }
    let pages = files
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let notes = models
                .read_page(&entry.path())
                .map_err(|error| format!("Page {}: {error}", index + 1))?;
            Ok(json!({ "pageIndex": index, "notes": notes }))
        })
        .collect::<Result<Vec<_>>>()?;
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
}
