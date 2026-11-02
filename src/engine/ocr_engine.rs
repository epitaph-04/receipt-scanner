use anyhow::{Result, anyhow};
use rusto::{
    DetectTextResult, ImageSource, InitializeConfig, OcrRunOptions, OutputGranularity, RustO,
};
use tokio::sync::{mpsc, oneshot};

/**
OCR engine: loaded once at startup, shared by every request.

Actor pattern — rusto's RTen inference session is not `Sync` (it is a
`Box<dyn InferenceSession>`), so instead of wrapping it in a `Mutex`, the
engine thread owns the `RustO` outright and processes one scan at a time
from a mailbox channel. Clones of `OcrEngine` are just handles to that
mailbox, which keeps the type `Send + Sync` for Axum state.

The worker runs inference directly on its own blocking thread; because
taking a scan is an async `send()`, the async runtime threads never block.
*/
type Job = (Vec<u8>, oneshot::Sender<Result<String>>);

const MAILBOX: usize = 8;

#[derive(Clone)]
pub struct OcrEngine {
    jobs: mpsc::Sender<Job>,
}

impl OcrEngine {
    pub fn new() -> Result<OcrEngine> {
        let rusto = RustO::initialize(InitializeConfig::ppv6(
            "models/det.rten",
            "models/rec.rten",
            "models/dict.txt",
        ))?;

        let (jobs, mut rx) = mpsc::channel::<Job>(MAILBOX);

        tokio::task::spawn_blocking(move || {
            let mut rusto = rusto;
            while let Some((image_bytes, reply)) = rx.blocking_recv() {
                let result = Self::run_ocr(&mut rusto, image_bytes);
                let _ = reply.send(result);
            }
        });

        Ok(Self { jobs })
    }

    pub async fn process(&self, image_bytes: Vec<u8>) -> Result<String> {
        let (reply, rx) = oneshot::channel();
        self.jobs
            .send((image_bytes, reply))
            .await
            .map_err(|_| anyhow!("OCR engine worker is gone"))?;
        rx.await.map_err(|_| anyhow!("OCR engine worker is gone"))?
    }

    /// Static: `OcrEngine` only holds the mailbox, so inference runs on the
    /// `&mut RustO` owned by the worker thread (see `new`).
    fn run_ocr(rust: &mut RustO, image_bytes: Vec<u8>) -> Result<String> {
        let result = rust.detect_text(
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
                let mut t = String::new();
                for item in items {
                    t.push_str(format!("{}\n", item.text).as_str());
                }
                t
            }
        })
    }
}
