//! TensorBoard TFEvent file writer.
//!
//! Writes `events.out.tfevents.{timestamp}.{hostname}` files that TensorBoard
//! reads natively. Protobufs are hand-serialized to avoid pulling in `prost`.

pub mod image_grid;

pub use image_grid::{RgbImage, build_depixy_comparison_grid};

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const COLORSPACE_RGB: i64 = 3;
static FILE_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// CRC32C (masked, as TFRecord requires)
// ---------------------------------------------------------------------------

fn masked_crc32c(data: &[u8]) -> u32 {
    let crc = crc32c::crc32c(data);
    // TFRecord mask: ((crc >> 15) | (crc << 17)) + 0xa282ead8
    crc.rotate_right(15).wrapping_add(0xa282ead8)
}

// ---------------------------------------------------------------------------
// Protobuf encoding helpers (wire format, no schema needed)
// ---------------------------------------------------------------------------

/// Encode a varint (LEB128).
fn encode_varint(buf: &mut Vec<u8>, mut val: u64) {
    loop {
        let byte = (val & 0x7f) as u8;
        val >>= 7;
        if val == 0 {
            buf.push(byte);
            return;
        }
        buf.push(byte | 0x80);
    }
}

/// Encode a protobuf tag (field number + wire type).
fn encode_tag(buf: &mut Vec<u8>, field: u32, wire_type: u32) {
    encode_varint(buf, ((field as u64) << 3) | wire_type as u64);
}

/// Encode a double field (wire type 1 = 64-bit).
fn encode_double(buf: &mut Vec<u8>, field: u32, val: f64) {
    encode_tag(buf, field, 1);
    buf.extend_from_slice(&val.to_le_bytes());
}

/// Encode a float field (wire type 5 = 32-bit).
fn encode_float(buf: &mut Vec<u8>, field: u32, val: f32) {
    encode_tag(buf, field, 5);
    buf.extend_from_slice(&val.to_le_bytes());
}

/// Encode a bytes/string field (wire type 2 = length-delimited).
fn encode_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    encode_tag(buf, field, 2);
    encode_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

/// Encode an int64/int32 field (wire type 0 = varint).
fn encode_int64(buf: &mut Vec<u8>, field: u32, val: i64) {
    encode_tag(buf, field, 0);
    encode_varint(buf, val as u64);
}

// ---------------------------------------------------------------------------
// TFEvent construction
// ---------------------------------------------------------------------------

/// Build a serialized `Event` protobuf with a scalar `Summary`.
///
/// Event proto:
///   field 1 (double): wall_time
///   field 2 (int64): step
///   field 5 (message): summary
///
/// Summary proto:
///   field 1 (repeated message): value
///
/// Summary.Value proto:
///   field 1 (string): tag
///   field 2 (float): simple_value
fn build_scalar_event(wall_time: f64, step: i64, tag: &str, value: f32) -> Vec<u8> {
    // Inner: Summary.Value
    let mut sv = Vec::new();
    encode_bytes(&mut sv, 1, tag.as_bytes());
    encode_float(&mut sv, 2, value);

    // Summary
    let mut summary = Vec::new();
    encode_bytes(&mut summary, 1, &sv);

    // Event
    let mut event = Vec::new();
    encode_double(&mut event, 1, wall_time);
    encode_int64(&mut event, 2, step);
    encode_bytes(&mut event, 5, &summary);

    event
}

/// Build a serialized `Event` protobuf with a text `Summary`.
///
/// Uses the tensor-based text encoding that TensorBoard expects:
///   Summary.Value.tag = tag
///   Summary.Value.metadata.plugin_data.plugin_name = "text"
///   Summary.Value.tensor = string_val containing the text
fn build_text_event(wall_time: f64, step: i64, tag: &str, text: &str) -> Vec<u8> {
    // SummaryMetadata.PluginData: field 1 = plugin_name
    let mut plugin_data = Vec::new();
    encode_bytes(&mut plugin_data, 1, b"text");

    // SummaryMetadata: field 1 = plugin_data
    let mut metadata = Vec::new();
    encode_bytes(&mut metadata, 1, &plugin_data);

    // TensorProto with string_val (field 8) and dtype=DT_STRING (field 1, value 7)
    let mut tensor = Vec::new();
    encode_int64(&mut tensor, 1, 7); // DT_STRING
    encode_bytes(&mut tensor, 8, text.as_bytes());

    // Summary.Value: tag(1), metadata(9), tensor(8)
    let mut sv = Vec::new();
    encode_bytes(&mut sv, 1, tag.as_bytes());
    encode_bytes(&mut sv, 9, &metadata);
    encode_bytes(&mut sv, 8, &tensor);

    // Summary: value(1)
    let mut summary = Vec::new();
    encode_bytes(&mut summary, 1, &sv);

    // Event
    let mut event = Vec::new();
    encode_double(&mut event, 1, wall_time);
    encode_int64(&mut event, 2, step);
    encode_bytes(&mut event, 5, &summary);

    event
}

/// Build a serialized `Event` protobuf with a histogram `Summary`.
///
/// HistogramProto:
///   field 1 (double): min
///   field 2 (double): max
///   field 3 (double): num
///   field 4 (double): sum
///   field 5 (double): sum_squares
///   field 6 (repeated double): bucket_limit
///   field 7 (repeated double): bucket
fn build_histogram_event(wall_time: f64, step: i64, tag: &str, values: &[f32]) -> Vec<u8> {
    let (histo_min, histo_max, histo_sum, histo_sum_sq) = if values.is_empty() {
        (0.0f64, 0.0, 0.0, 0.0)
    } else {
        let mut mn = f64::MAX;
        let mut mx = f64::MIN;
        let mut s = 0.0f64;
        let mut ss = 0.0f64;
        for &v in values {
            let v = v as f64;
            mn = mn.min(v);
            mx = mx.max(v);
            s += v;
            ss += v * v;
        }
        (mn, mx, s, ss)
    };

    // Generate ~30 exponential buckets covering the data range
    let n_buckets = 30usize;
    let mut limits = Vec::with_capacity(n_buckets + 1);
    let mut counts = vec![0.0f64; n_buckets + 1];

    if !values.is_empty() && histo_max > histo_min {
        let step_size = (histo_max - histo_min) / n_buckets as f64;
        for i in 0..n_buckets {
            limits.push(histo_min + step_size * (i + 1) as f64);
        }
        limits.push(f64::MAX);

        for &v in values {
            let v = v as f64;
            let idx = limits.iter().position(|&l| v <= l).unwrap_or(n_buckets);
            counts[idx] += 1.0;
        }
    } else {
        limits.push(f64::MAX);
        counts = vec![values.len() as f64];
    }

    // HistogramProto
    let mut histo = Vec::new();
    encode_double(&mut histo, 1, histo_min);
    encode_double(&mut histo, 2, histo_max);
    encode_double(&mut histo, 3, values.len() as f64);
    encode_double(&mut histo, 4, histo_sum);
    encode_double(&mut histo, 5, histo_sum_sq);
    for &l in &limits {
        encode_double(&mut histo, 6, l);
    }
    for &c in &counts {
        encode_double(&mut histo, 7, c);
    }

    // Summary.Value: tag(1), histo(5)
    let mut sv = Vec::new();
    encode_bytes(&mut sv, 1, tag.as_bytes());
    encode_bytes(&mut sv, 5, &histo);

    // Summary
    let mut summary = Vec::new();
    encode_bytes(&mut summary, 1, &sv);

    // Event
    let mut event = Vec::new();
    encode_double(&mut event, 1, wall_time);
    encode_int64(&mut event, 2, step);
    encode_bytes(&mut event, 5, &summary);

    event
}

/// Build a serialized `Event` protobuf with an image `Summary`.
///
/// Summary.Value proto:
///   field 1 (string): tag
///   field 4 (message): image (`Summary.Image`)
///
/// Summary.Image proto:
///   field 1 (int32): height
///   field 2 (int32): width
///   field 3 (int32): colorspace (3 = RGB)
///   field 4 (bytes): encoded_image_string (PNG bytes)
fn build_image_event(
    wall_time: f64,
    step: i64,
    tag: &str,
    width: u32,
    height: u32,
    png_bytes: &[u8],
) -> Vec<u8> {
    // Summary.Image
    let mut image = Vec::with_capacity(32 + png_bytes.len());
    encode_int64(&mut image, 1, height as i64);
    encode_int64(&mut image, 2, width as i64);
    encode_int64(&mut image, 3, COLORSPACE_RGB);
    encode_bytes(&mut image, 4, png_bytes);

    // Summary.Value: tag(1), image(4)
    let mut sv = Vec::with_capacity(16 + tag.len() + image.len());
    encode_bytes(&mut sv, 1, tag.as_bytes());
    encode_bytes(&mut sv, 4, &image);

    // Summary: value(1)
    let mut summary = Vec::with_capacity(8 + sv.len());
    encode_bytes(&mut summary, 1, &sv);

    // Event: wall_time(1), step(2), summary(5)
    let mut event = Vec::with_capacity(24 + summary.len());
    encode_double(&mut event, 1, wall_time);
    encode_int64(&mut event, 2, step);
    encode_bytes(&mut event, 5, &summary);

    event
}

fn encode_rgb_png(img: &RgbImage) -> std::io::Result<Vec<u8>> {
    img.validate()?;
    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, img.width, img.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(std::io::Error::other)?;
        writer
            .write_image_data(&img.data)
            .map_err(std::io::Error::other)?;
    }
    Ok(png_bytes)
}

// ---------------------------------------------------------------------------
// TFRecord framing
// ---------------------------------------------------------------------------

/// Format and write a complete TFRecord: `[u64 len][u32 crc(len)][data][u32 crc(data)]`.
///
/// The full record is assembled in a contiguous buffer before writing so
/// writer buffers never observe partial TFRecord headers or payloads.
fn format_record(data: &[u8]) -> Vec<u8> {
    let len = data.len() as u64;
    let len_bytes = len.to_le_bytes();
    let len_crc = masked_crc32c(&len_bytes);
    let data_crc = masked_crc32c(data);

    let mut record = Vec::with_capacity(8 + 4 + data.len() + 4);
    record.extend_from_slice(&len_bytes);
    record.extend_from_slice(&len_crc.to_le_bytes());
    record.extend_from_slice(data);
    record.extend_from_slice(&data_crc.to_le_bytes());
    record
}

fn write_record(writer: &mut impl Write, data: &[u8]) -> std::io::Result<()> {
    let record = format_record(data);
    writer.write_all(&record)
}

// ---------------------------------------------------------------------------
// TensorBoardLogger
// ---------------------------------------------------------------------------

/// Writes TFEvent files readable by `tensorboard --logdir`.
pub struct TensorBoardLogger {
    writer: BufWriter<File>,
    last_error: Option<std::io::Error>,
}

impl TensorBoardLogger {
    /// Create a new logger writing to `log_dir`.
    ///
    /// Creates `log_dir` if it doesn't exist. The event file is named
    /// `events.out.tfevents.{timestamp}.{hostname}.{pid}.{seq}` using atomic
    /// `create_new` file creation so concurrent or same-second runs never
    /// overwrite prior event files.
    pub fn new(log_dir: impl AsRef<Path>) -> std::io::Result<Self> {
        let log_dir = log_dir.as_ref();
        fs::create_dir_all(log_dir)?;

        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let hostname = hostname();
        let pid = std::process::id();
        let file = loop {
            let seq = FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let filename = format!("events.out.tfevents.{timestamp}.{hostname}.{pid}.{seq}");
            let path = log_dir.join(filename);
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(file) => break file,
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        };
        let mut writer = BufWriter::new(file);

        // Write file_version event (required by TensorBoard)
        let mut event = Vec::new();
        encode_double(&mut event, 1, wall_time());
        encode_bytes(&mut event, 3, b"brain.Event:2");
        write_record(&mut writer, &event)?;

        Ok(Self {
            writer,
            last_error: None,
        })
    }

    fn write_event_checked(&mut self, event: &[u8]) -> std::io::Result<()> {
        if let Some(prev) = &self.last_error {
            return Err(std::io::Error::new(prev.kind(), prev.to_string()));
        }
        if let Err(err) = write_record(&mut self.writer, event) {
            let ret = std::io::Error::new(err.kind(), err.to_string());
            self.last_error = Some(err);
            return Err(ret);
        }
        Ok(())
    }

    fn write_event_recorded(&mut self, event: &[u8]) {
        let _ = self.write_event_checked(event);
    }

    /// Returns the most recent buffered I/O error encountered by the logger, if any.
    pub fn last_error(&self) -> Option<&std::io::Error> {
        self.last_error.as_ref()
    }

    /// Takes and clears the most recent I/O error encountered by the logger, if any.
    pub fn take_error(&mut self) -> Option<std::io::Error> {
        self.last_error.take()
    }
}

fn wall_time() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn hostname() -> String {
    std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("HOST"))
        .unwrap_or_else(|_| "localhost".into())
}

impl TensorBoardLogger {
    pub fn log_scalar(&mut self, key: &str, value: f64, step: u64) {
        let event = build_scalar_event(wall_time(), step as i64, key, value as f32);
        self.write_event_recorded(&event);
    }

    pub fn log_scalars(&mut self, key: &str, values: &[(&str, f64)], step: u64) {
        for (sub_key, value) in values {
            let tag = format!("{key}/{sub_key}");
            let event = build_scalar_event(wall_time(), step as i64, &tag, *value as f32);
            self.write_event_recorded(&event);
        }
    }

    pub fn log_text(&mut self, key: &str, text: &str, step: u64) {
        let event = build_text_event(wall_time(), step as i64, key, text);
        self.write_event_recorded(&event);
    }

    pub fn log_histogram(&mut self, key: &str, values: &[f32], step: u64) {
        let event = build_histogram_event(wall_time(), step as i64, key, values);
        self.write_event_recorded(&event);
    }

    pub fn log_png_image(
        &mut self,
        tag: &str,
        width: u32,
        height: u32,
        png_bytes: &[u8],
        step: u64,
    ) {
        if width == 0 || height == 0 || png_bytes.is_empty() {
            self.last_error = Some(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid PNG image metadata or empty payload",
            ));
            return;
        }
        let event = build_image_event(wall_time(), step as i64, tag, width, height, png_bytes);
        self.write_event_recorded(&event);
    }

    pub fn log_rgb_image(&mut self, tag: &str, img: &RgbImage, step: u64) -> std::io::Result<()> {
        let png_bytes = encode_rgb_png(img)?;
        let event = build_image_event(
            wall_time(),
            step as i64,
            tag,
            img.width,
            img.height,
            &png_bytes,
        );
        self.write_event_checked(&event)
    }

    pub fn flush(&mut self) {
        let _ = self.flush_checked();
    }

    /// Flush buffered events and surface any prior or flush-time I/O error.
    pub fn flush_checked(&mut self) -> std::io::Result<()> {
        if let Some(err) = self.last_error.take() {
            return Err(err);
        }
        if let Err(err) = self.writer.flush() {
            let ret = std::io::Error::new(err.kind(), err.to_string());
            self.last_error = Some(err);
            return Err(ret);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_log_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tb_logger_test_{name}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn read_tfrecords(path: &Path) -> Vec<Vec<u8>> {
        let bytes = fs::read(path).unwrap();
        let mut cursor = 0usize;
        let mut records = Vec::new();
        while cursor < bytes.len() {
            assert!(cursor + 12 <= bytes.len(), "truncated TFRecord header");
            let len_slice = &bytes[cursor..cursor + 8];
            let len = u64::from_le_bytes(len_slice.try_into().unwrap()) as usize;
            let len_crc = u32::from_le_bytes(bytes[cursor + 8..cursor + 12].try_into().unwrap());
            assert_eq!(len_crc, masked_crc32c(len_slice), "length CRC mismatch");
            cursor += 12;

            assert!(cursor + len + 4 <= bytes.len(), "truncated TFRecord data");
            let data = &bytes[cursor..cursor + len];
            let data_crc =
                u32::from_le_bytes(bytes[cursor + len..cursor + len + 4].try_into().unwrap());
            assert_eq!(data_crc, masked_crc32c(data), "data CRC mismatch");
            cursor += len + 4;
            records.push(data.to_vec());
        }
        records
    }

    fn decode_varint(buf: &[u8], pos: &mut usize) -> u64 {
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            let b = buf[*pos];
            *pos += 1;
            result |= ((b & 0x7f) as u64) << shift;
            if (b & 0x80) == 0 {
                return result;
            }
            shift += 7;
        }
    }

    fn find_proto_fields(mut buf: &[u8]) -> Vec<(u32, u32, &[u8], u64)> {
        let mut fields = Vec::new();
        let mut pos = 0usize;
        while pos < buf.len() {
            let key = decode_varint(buf, &mut pos);
            let field = (key >> 3) as u32;
            let wire = (key & 0x7) as u32;
            match wire {
                0 => {
                    let val = decode_varint(buf, &mut pos);
                    fields.push((field, wire, &[][..], val));
                }
                1 => {
                    let slice = &buf[pos..pos + 8];
                    pos += 8;
                    fields.push((field, wire, slice, 0));
                }
                2 => {
                    let len = decode_varint(buf, &mut pos) as usize;
                    let slice = &buf[pos..pos + len];
                    pos += len;
                    fields.push((field, wire, slice, len as u64));
                }
                5 => {
                    let slice = &buf[pos..pos + 4];
                    pos += 4;
                    fields.push((field, wire, slice, 0));
                }
                _ => panic!("unexpected wire type {wire}"),
            }
        }
        let _ = &mut buf;
        fields
    }

    fn make_solid_frame(w: u32, h: u32, rgb: [u8; 3]) -> RgbImage {
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            data.extend_from_slice(&rgb);
        }
        RgbImage::new(w, h, data).unwrap()
    }

    #[test]
    fn test_image_event_protobuf_tags_and_fields() {
        let png_dummy = b"\x89PNG\r\n\x1a\nFAKE_PNG";
        let event_bytes = build_image_event(123.5, 42, "val/sample", 16, 12, png_dummy);
        let event_fields = find_proto_fields(&event_bytes);

        assert_eq!(event_fields[0].0, 1); // wall_time
        assert_eq!(event_fields[0].1, 1); // double
        assert_eq!(event_fields[1].0, 2); // step
        assert_eq!(event_fields[1].3, 42);
        assert_eq!(event_fields[2].0, 5); // summary

        let summary_fields = find_proto_fields(event_fields[2].2);
        assert_eq!(summary_fields.len(), 1);
        assert_eq!(summary_fields[0].0, 1); // value

        let sv_fields = find_proto_fields(summary_fields[0].2);
        assert_eq!(sv_fields[0].0, 1); // tag
        assert_eq!(sv_fields[0].2, b"val/sample");
        assert_eq!(sv_fields[1].0, 4); // image

        let img_fields = find_proto_fields(sv_fields[1].2);
        assert_eq!(img_fields[0].0, 1); // height
        assert_eq!(img_fields[0].3, 12);
        assert_eq!(img_fields[1].0, 2); // width
        assert_eq!(img_fields[1].3, 16);
        assert_eq!(img_fields[2].0, 3); // colorspace
        assert_eq!(img_fields[2].3, 3);
        assert_eq!(img_fields[3].0, 4); // encoded_image_string
        assert_eq!(img_fields[3].2, png_dummy);
    }

    #[test]
    fn test_logger_writes_valid_tfevents_for_all_summary_types() {
        let dir = temp_log_dir("all_types");
        {
            let mut logger = TensorBoardLogger::new(&dir).unwrap();
            logger.log_scalar("train/loss", 0.42, 1);
            logger.log_scalars("train/sub", &[("a", 1.0), ("b", 2.0)], 2);
            logger.log_text("run/note", "depixy smoke", 3);
            logger.log_histogram("weights/layer0", &[-1.0, 0.0, 0.5, 1.5], 4);

            let inputs = vec![
                make_solid_frame(8, 6, [200, 10, 10]),
                make_solid_frame(8, 6, [180, 20, 20]),
            ];
            let targets = vec![
                make_solid_frame(8, 6, [10, 200, 10]),
                make_solid_frame(8, 6, [20, 180, 20]),
            ];
            let preds = vec![
                make_solid_frame(8, 6, [10, 10, 200]),
                make_solid_frame(8, 6, [20, 20, 180]),
            ];
            let masks = vec![vec![1.0f32; 48], vec![0.5f32; 48]];
            let grid = build_depixy_comparison_grid(&inputs, &targets, &preds, Some(&masks));
            logger.log_rgb_image("val/depixy_sample", &grid, 5).unwrap();
            logger.flush_checked().unwrap();
        }

        let entries: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(entries.len(), 1);
        let records = read_tfrecords(&entries[0]);
        // file_version + 1 scalar + 2 scalars + 1 text + 1 histogram + 1 image = 7
        assert_eq!(records.len(), 7);

        // Verify the final record contains a valid PNG inside Summary.Image
        let ev_fields = find_proto_fields(&records[6]);
        let summary_bytes = ev_fields.iter().find(|f| f.0 == 5).unwrap().2;
        let sv_bytes = find_proto_fields(summary_bytes)[0].2;
        let img_bytes = find_proto_fields(sv_bytes)
            .iter()
            .find(|f| f.0 == 4)
            .unwrap()
            .2;
        let img_fields = find_proto_fields(img_bytes);
        let h = img_fields.iter().find(|f| f.0 == 1).unwrap().3;
        let w = img_fields.iter().find(|f| f.0 == 2).unwrap().3;
        let cs = img_fields.iter().find(|f| f.0 == 3).unwrap().3;
        let png = img_fields.iter().find(|f| f.0 == 4).unwrap().2;

        // 4 cols * 8px + 3 * 2px border = 38; 2 rows * 6px + 1 * 2px border = 14
        assert_eq!((w, h, cs), (38, 14, 3));
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_log_rgb_image_rejects_invalid_dimensions() {
        let dir = temp_log_dir("invalid_rgb");
        let mut logger = TensorBoardLogger::new(&dir).unwrap();

        let bad_len = RgbImage {
            width: 4,
            height: 4,
            data: vec![0; 10],
        };
        let err = logger.log_rgb_image("bad/len", &bad_len, 0).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

        let zero_dim = RgbImage {
            width: 0,
            height: 4,
            data: vec![],
        };
        let err = logger.log_rgb_image("bad/zero", &zero_dim, 0).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

        logger.log_png_image("bad/png", 4, 4, &[], 0);
        assert!(logger.take_error().is_some());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_format_record_buffers_whole_frame_atomically() {
        struct ShortFailWriter {
            buf: Vec<u8>,
            fail_on_write: bool,
        }
        impl Write for ShortFailWriter {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                if self.fail_on_write {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "simulated failure",
                    ));
                }
                self.buf.extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let event = build_scalar_event(1.0, 1, "x", 2.0);
        let mut w = ShortFailWriter {
            buf: Vec::new(),
            fail_on_write: true,
        };
        let err = write_record(&mut w, &event).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::BrokenPipe);
        assert!(
            w.buf.is_empty(),
            "failed write must leave zero partial bytes"
        );
    }

    #[test]
    fn test_comparison_grid_layout_with_and_without_masks() {
        let inputs = vec![
            make_solid_frame(4, 3, [255, 0, 0]),
            make_solid_frame(4, 3, [200, 0, 0]),
        ];
        let targets = vec![
            make_solid_frame(4, 3, [0, 255, 0]),
            make_solid_frame(4, 3, [0, 200, 0]),
        ];
        let preds = vec![
            make_solid_frame(4, 3, [0, 0, 255]),
            make_solid_frame(4, 3, [0, 0, 200]),
        ];

        let grid3 = build_depixy_comparison_grid(&inputs, &targets, &preds, None);
        // 3 * 4 + 2 * 2 = 16 wide; 2 * 3 + 1 * 2 = 8 high
        assert_eq!((grid3.width, grid3.height), (16, 8));
        assert_eq!(grid3.data.len(), 16 * 8 * 3);

        let px = |img: &RgbImage, x: u32, y: u32| -> [u8; 3] {
            let idx = ((y * img.width + x) * 3) as usize;
            [img.data[idx], img.data[idx + 1], img.data[idx + 2]]
        };

        // Frame 0 panels
        assert_eq!(px(&grid3, 0, 0), [255, 0, 0]);
        assert_eq!(px(&grid3, 4, 0), [32, 32, 32]); // col border
        assert_eq!(px(&grid3, 6, 0), [0, 255, 0]);
        assert_eq!(px(&grid3, 12, 0), [0, 0, 255]);
        // Row border
        assert_eq!(px(&grid3, 0, 3), [32, 32, 32]);
        // Frame 1 panels
        assert_eq!(px(&grid3, 0, 5), [200, 0, 0]);
        assert_eq!(px(&grid3, 6, 5), [0, 200, 0]);
        assert_eq!(px(&grid3, 12, 5), [0, 0, 200]);

        let masks = vec![vec![0.0; 12], vec![1.0; 12]];
        let grid4 = build_depixy_comparison_grid(&inputs, &targets, &preds, Some(&masks));
        // 4 * 4 + 3 * 2 = 22 wide; 8 high
        assert_eq!((grid4.width, grid4.height), (22, 8));
        assert_eq!(px(&grid4, 16, 0), [32, 32, 32]); // border before mask col
        assert_eq!(px(&grid4, 18, 0), [0, 0, 0]); // mask row 0 = 0.0
        assert_eq!(px(&grid4, 18, 5), [255, 255, 255]); // mask row 1 = 1.0
    }

    #[test]
    fn test_multiple_loggers_in_same_second_do_not_collide() {
        let dir = temp_log_dir("same_second");
        {
            let mut l1 = TensorBoardLogger::new(&dir).unwrap();
            let mut l2 = TensorBoardLogger::new(&dir).unwrap();
            l1.log_scalar("run/one", 1.0, 0);
            l2.log_scalar("run/two", 2.0, 1);
            l1.flush_checked().unwrap();
            l2.flush_checked().unwrap();
        }

        let mut files: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        files.sort();
        assert_eq!(files.len(), 2);
        for f in &files {
            let name = f.file_name().unwrap().to_string_lossy();
            assert!(
                name.starts_with("events.out.tfevents."),
                "unexpected filename {name}"
            );
            let recs = read_tfrecords(f);
            assert_eq!(recs.len(), 2); // file_version + 1 scalar
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
