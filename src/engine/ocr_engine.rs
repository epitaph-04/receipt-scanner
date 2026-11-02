use anyhow::{Result, anyhow};
use rusto::{
    DetectTextResult, ImageSource, InitializeConfig, OcrRunOptions, OutputGranularity, RustO,
};
use std::sync::{Arc, Mutex};

/**
OCR engine: loaded once at startup, shared by every request.
The `Mutex` guard is held inside `spawn_blocking`, so the synchronous
RTen inference never blocks the async runtime threads.
*/
#[derive(Clone)]
pub struct OcrEngine(Arc<Mutex<RustO>>);

impl OcrEngine {
    pub fn new() -> Result<OcrEngine> {
        let rusto = RustO::initialize(InitializeConfig::ppv6(
            "models/det.rten",
            "models/rec.rten",
            "models/dict.txt",
        ))?;
        Ok(OcrEngine(Arc::new(Mutex::new(rusto))))
    }

    pub async fn process(self: &Self, image_bytes: Vec<u8>) -> Result<String> {
        let ocr = self.0.clone();
        tokio::task::spawn_blocking(move || -> Result<String> {
            let mut ocr = ocr
                .lock()
                .map_err(|e| anyhow!("OCR engine lock poisoned: {e}"))?;
            let result = ocr.detect_text(
                &ImageSource::Bytes(image_bytes),
                &OcrRunOptions {
                    output: OutputGranularity::Spatial,
                    line_y_threshold: Some(0.5),
                    word_x_threshold: Some(0.4),
                    ..Default::default()
                },
            )?;

            Ok(match result {
                DetectTextResult::Spatial(text) => text,
                DetectTextResult::Structured(items) => {
                    let mut t = String::with_capacity(0);
                    for item in items {
                        t.push_str(format!("{}\n", item.text).as_str());
                    }
                    t
                }
            })
        })
        .await
        .map_err(|e| anyhow!("OCR task failed: {e}"))?
    }
}
