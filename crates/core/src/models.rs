//! The model catalog and a resumable, checksum-verified downloader.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::aligner::{self, Ctc, Input};
use crate::llama;
use crate::separate::{Arch, Layout, MdxNet, Spectral};
use crate::transcribe::Dialect;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Aligner,
    Separator,
    /// Writes down what is sung.
    Transcriber,
    /// Tells whose voice it is.
    Voice,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Kind {
    Aligner(Ctc),
    Separator(Arch),
    Transcriber(Dialect),
    Voice,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::Aligner => "aligner",
            Role::Separator => "separator",
            Role::Transcriber => "transcriber",
            Role::Voice => "voice",
        }
    }
}

impl Kind {
    pub fn role(self) -> Role {
        match self {
            Kind::Aligner(_) => Role::Aligner,
            Kind::Separator(_) => Role::Separator,
            Kind::Transcriber(_) => Role::Transcriber,
            Kind::Voice => Role::Voice,
        }
    }
}

pub struct RemoteFile {
    /// Path inside the model's directory.
    pub name: &'static str,
    pub url: &'static str,
    pub size: u64,
    /// None when nobody published one, as for a file from a plain web address.
    pub sha256: Option<&'static str>,
}

pub struct Model {
    pub id: &'static str,
    pub name: &'static str,
    pub role: Role,
    pub kind: Kind,
    pub description: &'static str,
    pub files: &'static [RemoteFile],
    /// Peak GPU memory (MB) while running, weights included: the larger of WebGPU and CUDA on an RTX 5080,
    /// plus headroom where sampling missed allocation spikes. 0 for models that always run on the CPU.
    pub vram_mb: u32,
    /// Peak RAM (MB) when running on the CPU, measured.
    pub ram_mb: u32,
    /// Wall-clock seconds per minute of audio on 8 CPU threads (measured on 32 and scaled); drives the "slow" badge.
    pub cpu_secs_per_min: u32,
    pub license: &'static str,
    pub languages: &'static str,
    /// The ONNX graph (for transcribers the GGUF file) to load, relative to the model directory.
    pub entry: &'static str,
    /// Where the user added it from; None for the built-in models.
    pub source: Option<&'static str>,
}

macro_rules! hf {
    ($repo:literal, $rev:literal, $path:literal) => {
        concat!("https://huggingface.co/", $repo, "/resolve/", $rev, "/", $path)
    };
}

/// Meta Omnilingual ASR CTC: cased characters of every script.
const OMNILINGUAL: Kind = Kind::Aligner(Ctc { input: Input::Waveform { normalize: true }, blank: 0, holds: false, late: 0, knows_music: false });

/// 8 s chunks in, frame by frame, and masks out, bin by bin.
const BS_ROFORMER: Spectral = Spectral {
    hop: 441,
    frames: 801,
    input: Layout { first: 0, channel: 2, bin: 4, frame: 4100, part: 1 },
    output: Layout { first: 0, channel: 2 * 801, bin: 4 * 801, frame: 2, part: 1 },
    masks: true,
};

/// 8 s chunks and the vocals' own spectrum, the real numbers of a channel before its imaginary ones.
const MEL_ROFORMER: Spectral = {
    let layout = Layout { first: 0, channel: 2 * 1025 * 801, bin: 801, frame: 1, part: 1025 * 801 };
    Spectral { hop: 441, frames: 801, input: layout, output: layout, masks: false }
};

const OMNI_TOKENIZER_SHA: &str = "8aa11a1092142ef472537476ef6e76541123e2f0d789b79f3ebd119008240b1e";

const SOLOVEY_1: &[RemoteFile] = &[
    RemoteFile { name: "model.safetensors", url: hf!("qqqnnnttt/Solovey", "c26d3990a4f981bb326e7ad178807dce3ce5c70b", "model.safetensors"), size: 2_325_850_852, sha256: Some("01765f0f32f5f391c1eb4876eb4a203d7cf33ce8e479b1fbfc3ca3d5b29e9402") },
    RemoteFile { name: "config.json", url: hf!("qqqnnnttt/Solovey", "c26d3990a4f981bb326e7ad178807dce3ce5c70b", "config.json"), size: 1_887, sha256: Some("8800c05503f4ef78e37db8726036e598845fa35dbc2be7ba921326122d8cc5f4") },
    RemoteFile { name: "vocab.json", url: hf!("qqqnnnttt/Solovey", "c26d3990a4f981bb326e7ad178807dce3ce5c70b", "vocab.json"), size: 12_488, sha256: Some("2d9fa2ffb8a0b24ddc33cd30b6a7217dcda08a0a55115d50df9cd9ee23aae6ff") },
];

const SOLOVEY_1_1: &[RemoteFile] = &[
    RemoteFile { name: "model.safetensors", url: hf!("qqqnnnttt/Solovey", "2387f70951928cd2a12c27c5ca0a1a5799c207c3", "model.safetensors"), size: 2_325_850_852, sha256: Some("47038dbd4616866bef5335dd6feb9d5849555b1cedf3c25e268adcddb82eeb06") },
    RemoteFile { name: "config.json", url: hf!("qqqnnnttt/Solovey", "2387f70951928cd2a12c27c5ca0a1a5799c207c3", "config.json"), size: 1_913, sha256: Some("e2770287e26c70add18c76dadc542aef7a8e28cbf405185e2042264da174faf4") },
    RemoteFile { name: "vocab.json", url: hf!("qqqnnnttt/Solovey", "2387f70951928cd2a12c27c5ca0a1a5799c207c3", "vocab.json"), size: 12_488, sha256: Some("2d9fa2ffb8a0b24ddc33cd30b6a7217dcda08a0a55115d50df9cd9ee23aae6ff") },
    // Last, so that the ones before it are all of 1.1 as 0.12.0 came with it.
    RemoteFile { name: "adlibs.safetensors", url: hf!("qqqnnnttt/Solovey", "2387f70951928cd2a12c27c5ca0a1a5799c207c3", "adlibs.safetensors"), size: 195_348_138, sha256: Some("482429afa78f8f1e338d167dc03f7cd927daa050f8992879ed4703a914346330") },
];

/// Earlier versions of built-in models, for folders that don't say which one they hold (from up to 0.11, or put there
/// by hand): the model's id, their name and files. When the catalog moves on from one, it goes here, so that people who
/// have it can keep using it until the new one is there. They run like the catalog's version, so its `kind` has to fit
/// them too.
pub(crate) static BEFORE: &[(&str, &str, &[RemoteFile])] = &[("solovey", "Solovey 1.0", SOLOVEY_1), ("solovey", "Solovey 1.1", SOLOVEY_1_1.split_at(3).0)];

pub static CATALOG: &[Model] = &[
    Model {
        id: "solovey",
        name: "Solovey 1.1",
        role: Role::Aligner,
        kind: Kind::Aligner(Ctc { input: Input::Fbank, blank: 0, holds: false, late: 1, knows_music: true }),
        description: "Music Lyrics fine-tuned on rap. Hears lyrics best of all in our tests and works on the full mix, without vocal separation. Tells adlibs from the lead, to time them better. Knows the same characters as Music Lyrics.",
        files: SOLOVEY_1_1,
        vram_mb: 3_900,
        ram_mb: 4_400,
        cpu_secs_per_min: 23,
        license: "MIT",
        languages: "Latin, Cyrillic, Greek, Arabic, Hebrew, Thai, Japanese, Korean and common Chinese characters",
        entry: "model.safetensors",
        source: None,
    },
    Model {
        id: "solovey-1",
        name: "Solovey 1.0",
        role: Role::Aligner,
        kind: Kind::Aligner(Ctc { input: Input::Fbank, blank: 0, holds: false, late: 1, knows_music: true }),
        description: "The first Solovey, for those who prefer it: it is never updated to a later one. Times words about as well as 1.1 but gets more letters wrong.",
        files: SOLOVEY_1,
        vram_mb: 3_500,
        ram_mb: 4_000,
        cpu_secs_per_min: 20,
        license: "MIT",
        languages: "Latin, Cyrillic, Greek, Arabic, Hebrew, Thai, Japanese, Korean and common Chinese characters",
        entry: "model.safetensors",
        source: None,
    },
    Model {
        id: "omni-300m",
        name: "Omnilingual 300M",
        role: Role::Aligner,
        kind: OMNILINGUAL,
        description: "Meta's Omnilingual ASR (CTC, 1,600+ languages). Small and fast; runs fine on CPU.",
        files: &[
            RemoteFile { name: "model.onnx", url: hf!("EmreAkgul/omniASR-CTC-300M-v2-ONNX", "6c1096d65763f1d268a7ed61fe8874596f0a4eb8", "model.onnx"), size: 1_304_471_269, sha256: Some("5456d762fdd2f37de86999cddcd6829cee93ef0729f2cb485c5fc7830b0ebeeb") },
            RemoteFile { name: "tokenizer.model", url: hf!("EmreAkgul/omniASR-CTC-300M-v2-ONNX", "6c1096d65763f1d268a7ed61fe8874596f0a4eb8", "tokenizer.model"), size: 91_481, sha256: Some(OMNI_TOKENIZER_SHA) },
        ],
        vram_mb: 2_500,
        ram_mb: 3_100,
        cpu_secs_per_min: 12,
        license: "Apache-2.0",
        languages: "1,600+ languages",
        entry: "model.onnx",
        source: None,
    },
    Model {
        id: "omni-1b",
        name: "Omnilingual 1B",
        role: Role::Aligner,
        kind: OMNILINGUAL,
        description: "Omnilingual ASR 1B (fp16 weights). The one to choose for lyrics in scripts Solovey doesn't know. Places most words very closely, but loses its place in a song more often.",
        files: &[
            RemoteFile { name: "model.onnx", url: hf!("EmreAkgul/omniASR-CTC-1B-v2-ONNX", "55ee8ae7d0b566aa87c78276f8dc37103896e56c", "fp16/model.onnx"), size: 1_327_125, sha256: Some("0940bddb44754fc3bc31860f4034eacb8e077a2b7b1fe9abd2184d2330bd7f64") },
            RemoteFile { name: "model.onnx.data", url: hf!("EmreAkgul/omniASR-CTC-1B-v2-ONNX", "55ee8ae7d0b566aa87c78276f8dc37103896e56c", "fp16/model.onnx.data"), size: 1_987_614_912, sha256: Some("8a27d62d90f8956de3ffa7eb7c4ce6807d6b34997152c1293c26415fce23d0a7") },
            RemoteFile { name: "tokenizer.model", url: hf!("EmreAkgul/omniASR-CTC-1B-v2-ONNX", "55ee8ae7d0b566aa87c78276f8dc37103896e56c", "tokenizer.model"), size: 91_481, sha256: Some(OMNI_TOKENIZER_SHA) },
        ],
        vram_mb: 3_500,
        ram_mb: 6_900,
        cpu_secs_per_min: 27,
        license: "Apache-2.0",
        languages: "1,600+ languages",
        entry: "model.onnx",
        source: None,
    },
    Model {
        id: "omni-3b",
        name: "Omnilingual 3B",
        role: Role::Aligner,
        kind: OMNILINGUAL,
        description: "Omnilingual ASR 3B (fp16 weights). Times words like 1B in our tests and transcribes clean vocals best, but runs slower and rates its own confidence low, so more words get flagged for review.",
        files: &[
            RemoteFile { name: "model.onnx", url: hf!("EmreAkgul/omniASR-CTC-3B-v2-ONNX", "8fb58071aa9c65f99e3a0cbd6a1d2cb79400298f", "fp16/model.onnx"), size: 1_651_271, sha256: Some("af71f4451bcf228bfb550097332eb4fe8d2ab9f696ec866286ca79056d379590") },
            RemoteFile { name: "model.onnx.data", url: hf!("EmreAkgul/omniASR-CTC-3B-v2-ONNX", "8fb58071aa9c65f99e3a0cbd6a1d2cb79400298f", "fp16/model.onnx.data"), size: 6_241_560_768, sha256: Some("854a5ada33031dd78f266d115d825082396044eb0495a4a8980306cc422dd6bd") },
            RemoteFile { name: "tokenizer.model", url: hf!("EmreAkgul/omniASR-CTC-3B-v2-ONNX", "8fb58071aa9c65f99e3a0cbd6a1d2cb79400298f", "tokenizer.model"), size: 91_481, sha256: Some(OMNI_TOKENIZER_SHA) },
        ],
        vram_mb: 7_600,
        ram_mb: 17_300,
        cpu_secs_per_min: 58,
        license: "Apache-2.0",
        languages: "1,600+ languages",
        entry: "model.onnx",
        source: None,
    },
    Model {
        id: "omni-7b",
        name: "Omnilingual 7B",
        role: Role::Aligner,
        kind: OMNILINGUAL,
        description: "Omnilingual ASR 7B (fp16 weights). The largest model, but it timed rap vocals slightly worse than 1B and 3B in our tests. Needs about 16 GB of free GPU memory.",
        files: &[
            RemoteFile { name: "model.onnx", url: hf!("EmreAkgul/omniASR-CTC-7B-v2-ONNX", "b291c0ff68e5b23232be49231d4d42fc4cff2c23", "fp16/model.onnx"), size: 3_500_941, sha256: Some("5db601452f6590bee00550f73064b74fee5d95f3fc8ca66e4d720289a6130d9f") },
            RemoteFile { name: "model.onnx.data", url: hf!("EmreAkgul/omniASR-CTC-7B-v2-ONNX", "b291c0ff68e5b23232be49231d4d42fc4cff2c23", "fp16/model.onnx.data"), size: 13_093_906_624, sha256: Some("ce9d88bfd21c14b6ef69fdff5437b2b271c67a1be9b4dd048ee35d987a87decc") },
            RemoteFile { name: "tokenizer.model", url: hf!("EmreAkgul/omniASR-CTC-7B-v2-ONNX", "b291c0ff68e5b23232be49231d4d42fc4cff2c23", "tokenizer.model"), size: 91_481, sha256: Some(OMNI_TOKENIZER_SHA) },
        ],
        vram_mb: 14_500,
        ram_mb: 35_500,
        cpu_secs_per_min: 122,
        license: "Apache-2.0",
        languages: "1,600+ languages",
        entry: "model.onnx",
        source: None,
    },
    Model {
        id: "music-lyrics",
        name: "Music Lyrics (w2v-BERT)",
        role: Role::Aligner,
        kind: Kind::Aligner(Ctc { input: Input::Fbank, blank: 0, holds: false, late: 1, knows_music: true }),
        description: "Trained on songs rather than speech, so it hears lyrics better than Omnilingual and works on the full mix, without vocal separation. Knows far fewer characters than Omnilingual.",
        files: &[
            RemoteFile { name: "model.safetensors", url: hf!("mrfakename/w2v-bert-2.0-music-lyrics-ctc", "1be91455793f86de803ac0707303a0998e423ce1", "model.safetensors"), size: 2_325_850_852, sha256: Some("4293e75411c7fca47d553a0237fefe37694bf004253e9e4fe6fd7c84483d5b9d") },
            RemoteFile { name: "config.json", url: hf!("mrfakename/w2v-bert-2.0-music-lyrics-ctc", "1be91455793f86de803ac0707303a0998e423ce1", "config.json"), size: 1_863, sha256: Some("e6783eb91bda47dac26e32c7ed0abf8cbaf8d558b28fa3e85788030b76b11e55") },
            RemoteFile { name: "vocab.json", url: hf!("mrfakename/w2v-bert-2.0-music-lyrics-ctc", "1be91455793f86de803ac0707303a0998e423ce1", "vocab.json"), size: 12_488, sha256: Some("2d9fa2ffb8a0b24ddc33cd30b6a7217dcda08a0a55115d50df9cd9ee23aae6ff") },
        ],
        vram_mb: 3_500,
        ram_mb: 4_000,
        cpu_secs_per_min: 20,
        license: "MIT",
        languages: "Latin, Cyrillic, Greek, Arabic, Hebrew, Thai, Japanese, Korean and common Chinese characters",
        entry: "model.safetensors",
        source: None,
    },
    Model {
        id: "mdx-voc-ft",
        name: "UVR MDX-Net Voc FT",
        role: Role::Separator,
        kind: Kind::Separator(Arch::MdxNet(MdxNet { n_fft: 7680, dim_f: 3072, dim_t: 256, compensate_permille: 1021, predicts_music: false })),
        description: "Removes the beat before aligning. Fast on GPU and usable on CPU.",
        files: &[RemoteFile { name: "model.onnx", url: "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx", size: 66_762_490, sha256: Some("534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111") }],
        vram_mb: 2_600,
        ram_mb: 2_500,
        cpu_secs_per_min: 25,
        license: "UVR public model (terms unverified)",
        languages: "any",
        entry: "model.onnx",
        source: None,
    },
    Model {
        id: "kim-vocal-2",
        name: "UVR MDX-Net Kim Vocal 2",
        role: Role::Separator,
        kind: Kind::Separator(Arch::MdxNet(MdxNet { n_fft: 7680, dim_f: 3072, dim_t: 256, compensate_permille: 1009, predicts_music: false })),
        description: "Kimberley Jensen's vocal model on the same network as Voc FT, trained separately. Same speed and memory, and it timed lines the same in our tests.",
        files: &[RemoteFile { name: "model.onnx", url: "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx", size: 66_759_214, sha256: Some("ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b") }],
        vram_mb: 2_600,
        ram_mb: 2_500,
        cpu_secs_per_min: 25,
        license: "UVR public model (terms unverified)",
        languages: "any",
        entry: "model.onnx",
        source: None,
    },
    Model {
        id: "bs-roformer",
        name: "BS-RoFormer (viperx 1297)",
        role: Role::Separator,
        kind: Kind::Separator(Arch::Spectral(BS_ROFORMER)),
        description: "A band-split transformer that separates vocals far more cleanly than the MDX-Net models (12.9 dB vocal SDR on MUSDB18-HQ), so the aligner hears the words better, though line timing matched Voc FT in our tests. About 7x slower than Voc FT on a GPU and very slow on the CPU.",
        files: &[
            RemoteFile { name: "bs_roformer_ep317_sdr12.9755.onnx", url: hf!("xycld/BS-RoFormer-ONNX", "f020228f4d25616c8ff4146c339c33687c0be43f", "bs_roformer_ep317_sdr12.9755.onnx"), size: 4_870_922, sha256: Some("357837834747cbf3cd680bfab33f9bfd08b99d493d8dfabc84b92e59e4fcfe73") },
            RemoteFile { name: "bs_roformer_ep317_sdr12.9755.onnx.data", url: hf!("xycld/BS-RoFormer-ONNX", "f020228f4d25616c8ff4146c339c33687c0be43f", "bs_roformer_ep317_sdr12.9755.onnx.data"), size: 639_959_040, sha256: Some("3f3677f7ed3801f7415db4b4c900e6e81f4f41d5b4bc83c0bf899c353b2f9995") },
        ],
        vram_mb: 11_000,
        ram_mb: 8_900,
        cpu_secs_per_min: 850,
        license: "MIT (ONNX export); weights trained by viperx, terms unverified",
        languages: "any",
        entry: "bs_roformer_ep317_sdr12.9755.onnx",
        source: None,
    },
    Model {
        id: "mel-roformer",
        name: "Mel-Band RoFormer (Kim)",
        role: Role::Separator,
        kind: Kind::Separator(Arch::Spectral(MEL_ROFORMER)),
        description: "The same kind of network as BS-RoFormer in less than half the time and memory. Still slower than the MDX-Net models, and very slow on the CPU.",
        files: &[RemoteFile { name: "mel-roformer.fp16.onnx", url: hf!("audiojs/mel-roformer", "c1aba02c00a0bee852d6754fe6ede8164f90a4b3", "mel-roformer.fp16.onnx"), size: 464_050_097, sha256: Some("adcbbb826f12453fbb86652b503242d565a9c81cdef1bca2fe0e54752eba91ef") }],
        vram_mb: 5_000,
        ram_mb: 4_700,
        cpu_secs_per_min: 510,
        license: "MIT",
        languages: "any",
        entry: "mel-roformer.fp16.onnx",
        source: None,
    },
    Model {
        id: "cohere-transcribe",
        name: "Cohere Transcribe 2.0",
        role: Role::Transcriber,
        kind: Kind::Transcriber(Dialect::CohereTranscribe),
        description: "Writes down sung lyrics best in our tests, in the 14 languages it knows.",
        files: &[
            RemoteFile { name: "cohere-transcribe-2.0-Q8_0.gguf", url: hf!("ggml-org/cohere-transcribe-2.0-GGUF", "b26fe47af11efd31155c56ae45299a56840fcfb8", "cohere-transcribe-2.0-Q8_0.gguf"), size: 160_930_880, sha256: Some("5f116bff673ecc27741874ee67d1a21e81afac19ea6bdf0444a49d91dbf1077b") },
            RemoteFile { name: "mmproj-cohere-transcribe-2.0-Q8_0.gguf", url: hf!("ggml-org/cohere-transcribe-2.0-GGUF", "b26fe47af11efd31155c56ae45299a56840fcfb8", "mmproj-cohere-transcribe-2.0-Q8_0.gguf"), size: 2_105_130_240, sha256: Some("0e454afa0be67a1bd0b9bd9ee04ddd3edaec613a0ba709d0ef9b067000b94a7a") },
        ],
        vram_mb: 2_700,
        ram_mb: 2_700,
        cpu_secs_per_min: 11,
        license: "Apache-2.0",
        languages: "Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese",
        entry: "cohere-transcribe-2.0-Q8_0.gguf",
        source: None,
    },
    Model {
        id: "qwen3-asr",
        name: "Qwen3-ASR 1.7B",
        role: Role::Transcriber,
        kind: Kind::Transcriber(Dialect::Qwen3Asr),
        description: "Knows more languages than Cohere Transcribe, Turkish and Russian among them, but gets more words wrong in the ones they share. Its Ukrainian is a rough draft.",
        files: &[
            RemoteFile { name: "Qwen3-ASR-1.7B-Q8_0.gguf", url: hf!("ggml-org/Qwen3-ASR-1.7B-GGUF", "3b2c29585c2180452ccb14d3b6b58127f352400d", "Qwen3-ASR-1.7B-Q8_0.gguf"), size: 2_165_035_232, sha256: Some("cd5f5ce9d7c9c03ff47d54d7f2726e63a39e61e3001640c5d08b6e4d3aed1e6d") },
            RemoteFile { name: "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf", url: hf!("ggml-org/Qwen3-ASR-1.7B-GGUF", "3b2c29585c2180452ccb14d3b6b58127f352400d", "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf"), size: 355_709_376, sha256: Some("24eaf9a96fa94fe36ed0c1de68d44cccdb3f2229ee614e5b1b5bab951bc37883") },
        ],
        vram_mb: 3_200,
        ram_mb: 3_600,
        cpu_secs_per_min: 22,
        license: "Apache-2.0",
        languages: "30 languages, and a rough Ukrainian",
        entry: "Qwen3-ASR-1.7B-Q8_0.gguf",
        source: None,
    },
    Model {
        id: crate::singers::MODEL,
        name: "ReDimNet-M",
        role: Role::Voice,
        kind: Kind::Voice,
        description: "Hears whose voice it is, to mark which of two singers sings each line. Small, and always runs on the CPU.",
        files: &[RemoteFile { name: "model.pt", url: "https://github.com/IDRnD/ReDimNet/releases/download/latest/M-vb2%2Bvox2%2Bcnc-ft_mix.pt", size: 19_726_074, sha256: Some("1e0716c2f351e79df054554f17c525b899045d2d05e4c839208b975e87d94e6a") }],
        vram_mb: 0,
        ram_mb: 250,
        cpu_secs_per_min: 2,
        license: "MIT",
        languages: "any",
        entry: "model.pt",
        source: None,
    },
];

/// The built-in models, then the ones the user added.
pub fn all() -> Vec<&'static Model> {
    CATALOG.iter().map(crate::custom::held).chain(crate::custom::models()).collect()
}

pub fn get(id: &str) -> Option<&'static Model> {
    CATALOG.iter().find(|m| m.id == id).map(crate::custom::held).or_else(|| crate::custom::models().into_iter().find(|m| m.id == id))
}

#[cfg(test)]
thread_local! {
    /// Tests that install models do it in a folder of their own.
    pub(crate) static TEST_DIR: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

pub fn models_dir() -> PathBuf {
    #[cfg(test)]
    if let Some(dir) = TEST_DIR.with_borrow(Clone::clone) {
        return dir;
    }
    std::env::var_os("SOLOVEYKO_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| dirs::data_local_dir().unwrap_or_else(|| PathBuf::from(".")).join("soloveyko").join("models"))
}

impl Model {
    pub fn dir(&self) -> PathBuf {
        models_dir().join(self.id)
    }

    pub fn entry_path(&self) -> PathBuf {
        self.dir().join(self.entry)
    }

    /// The graph to hand ONNX Runtime. Separators with a weights file may keep shape tensors in it, which the
    /// runtime can't read during shape inference, so it loads a copy with those inlined. A checkpoint gets a
    /// graph written for it.
    pub fn session_path(&self) -> Result<PathBuf> {
        match self.kind {
            Kind::Separator(_) if self.files.len() > 1 => crate::onnx_inline::prepare(&self.entry_path()),
            Kind::Aligner(_) if self.entry.ends_with(".safetensors") => {
                let weights: Vec<&str> = self.files.iter().map(|f| f.name).filter(|n| n.ends_with(".safetensors")).collect();
                crate::native::prepare(&self.dir(), &weights, aligner::INPUT)
            }
            Kind::Voice => crate::singers::prepare(&self.dir()),
            _ => Ok(self.entry_path()),
        }
    }

    /// The part of a transcriber that hears, which comes as a file of its own.
    pub fn ear_path(&self) -> Option<PathBuf> {
        self.files.iter().find(|f| matches!(self.kind, Kind::Transcriber(_)) && f.name != self.entry).map(|f| self.dir().join(f.name))
    }

    /// When the version in its folder was put there, since another one can take its place under the same id.
    pub fn added(&self) -> Option<SystemTime> {
        fs::metadata(self.dir().join(crate::custom::MANIFEST)).ok()?.modified().ok()
    }

    pub fn download_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// Installed means every file is present with its final size (checksums are verified at download time), and
    /// for transcribers also the program that runs them.
    pub fn installed(&self) -> bool {
        self.missing().is_none()
    }

    /// Why this model can't run yet.
    pub fn missing(&self) -> Option<String> {
        if self.lacks_files() {
            Some(format!("{} is not downloaded yet", self.name))
        } else if self.role == Role::Transcriber && !llama::installed() {
            Some(format!("llama.cpp, the program that runs {}, is not downloaded yet", self.name))
        } else {
            None
        }
    }

    pub(crate) fn lacks_files(&self) -> bool {
        self.missing_files().next().is_some()
    }

    fn missing_files(&self) -> impl Iterator<Item = &'static RemoteFile> {
        self.missing_from(self.dir())
    }

    pub(crate) fn missing_from(&self, dir: PathBuf) -> impl Iterator<Item = &'static RemoteFile> {
        self.files.iter().filter(move |f| !fs::metadata(dir.join(f.name)).is_ok_and(|m| m.len() == f.size))
    }

    fn missing_program(&self) -> u64 {
        if self.role == Role::Transcriber { llama::missing_bytes() } else { 0 }
    }

    /// What [`Model::download`] still has to fetch. A file that has only partly arrived counts as a whole.
    pub fn missing_bytes(&self) -> u64 {
        self.missing_program() + self.missing_files().map(|f| f.size).sum::<u64>()
    }

    /// Fetches what is missing. `progress` gets the bytes done and [`Model::missing_bytes`] as it was at the start.
    pub fn download(&self, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, u64)) -> Result<()> {
        if self.source.is_none() && self.lacks_files() {
            crate::custom::Manifest::from(self).save_in(&self.dir())?;
        }
        let files: Vec<_> = self.missing_files().collect();
        let done = self.missing_program();
        let total = done + files.iter().map(|f| f.size).sum::<u64>();
        if self.role == Role::Transcriber {
            // First, since it tells right away when this computer can't run the model.
            llama::install(cancel, &mut |n| progress(n, total))?;
        }
        // Another window may have removed it. Downloading on would leave files no list shows.
        let listed = || self.source.is_none() || self.added().is_some();
        self.fetch(&files, &self.dir(), &listed, cancel, &mut |n| progress(done + n, total))?;
        if self.role == Role::Transcriber {
            // Deleting another transcriber before this one's files began to arrive takes llama.cpp along.
            llama::install(cancel, &mut |_| {})?;
        }
        progress(total, total);
        Ok(())
    }

    /// Downloads `files` to `dir` as long as the model is `wanted`.
    pub(crate) fn fetch(&self, files: &[&RemoteFile], dir: &Path, wanted: &dyn Fn() -> bool, cancel: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<()> {
        let mut done = 0;
        for f in files {
            // Stalls and dropped connections are common on multi-GB files; each retry resumes from the .part file.
            let mut attempt = 0;
            loop {
                ensure!(wanted(), "{} was removed from the list", self.name);
                match fetch(f, &dir.join(f.name), cancel, &mut |n| progress(done + n)) {
                    Ok(()) => break,
                    Err(e) if attempt < 8 && !f.url.starts_with(crate::hub::DISK) && !cancel.load(Ordering::Relaxed) && !disk_full(&e) && !e.to_string().contains("checksum") => {
                        attempt += 1;
                        std::thread::sleep(Duration::from_secs(2 * attempt));
                    }
                    Err(e) => return Err(e),
                }
            }
            done += f.size;
        }
        Ok(())
    }

    pub fn delete(&self) -> Result<()> {
        crate::update::drop_waiting(self.id)?;
        if self.dir().exists() {
            fs::remove_dir_all(self.dir())?;
        }
        if self.role == Role::Transcriber {
            llama::remove_unless(|| all().iter().any(|m| m.role == Role::Transcriber && m.begun()))?;
        }
        Ok(())
    }

    /// Whether any file of it has arrived, or some of one.
    pub fn begun(&self) -> bool {
        let dir = self.dir();
        self.files.iter().any(|f| dir.join(f.name).exists() || with_suffix(&dir.join(f.name), ".part").exists())
    }
}

/// Bytes per ranged request. Hugging Face's CDN throttles each connection to a few MB/s,
/// so large files download as many chunks over parallel connections.
const CHUNK: u64 = 16 << 20;
const CONNECTIONS: usize = 12;
/// Some CDN connections crawl at tens of KB/s; below this rate over a 10 s window, reconnect.
const MIN_BYTES_PER_10S: u64 = 2 << 20;

#[derive(Debug)]
struct SlowConnection;
impl std::fmt::Display for SlowConnection {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("connection too slow")
    }
}
impl std::error::Error for SlowConnection {}

pub(crate) fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .user_agent("soloveyko/0.1")
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(30)))
        .redirect_auth_headers(ureq::config::RedirectAuthHeaders::SameHost)
        .build()
        .into()
}

/// A request for `url`, signed in to Hugging Face with `HF_TOKEN` when it is set, for private and gated models.
pub(crate) fn request(agent: &ureq::Agent, url: &str) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
    let request = agent.get(url);
    match std::env::var("HF_TOKEN") {
        Ok(token) if url.starts_with("https://huggingface.co/") && !token.is_empty() => request.header("Authorization", format!("Bearer {token}")),
        _ => request,
    }
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// Downloads `file` to `dest` through `dest.part`, resuming a partial download and verifying the checksum
/// before the atomic rename. Re-running after success is a no-op.
pub(crate) fn fetch(file: &RemoteFile, dest: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<()> {
    if fs::metadata(dest).is_ok_and(|m| m.len() == file.size) {
        return Ok(());
    }
    fs::create_dir_all(dest.parent().context("no parent dir")?)?;
    let part = with_suffix(dest, ".part");
    if let Some(from) = file.url.strip_prefix(crate::hub::DISK) {
        copy(Path::new(from), &part, cancel, progress).with_context(|| format!("copying {from}"))?;
        ensure!(fs::metadata(&part)?.len() == file.size, "{from} has changed since the model was added");
        return Ok(fs::rename(&part, dest)?);
    }
    let log = with_suffix(dest, ".part.chunks");
    fetch_chunks(file, &part, &log, cancel, progress)?;
    fs::remove_file(&log).ok();
    let got = checksum(&part)?;
    if let Some(expected) = file.sha256.filter(|e| *e != got) {
        fs::remove_file(&part).ok();
        bail!("checksum mismatch for {}: got {got}, expected {expected}", file.url);
    }
    // A file with its final name counts as complete, so a power cut must not take back any of it.
    flush(&part)?;
    fs::rename(&part, dest)?;
    Ok(())
}

/// Waits until the file is on the disk and not only on its way there.
pub(crate) fn flush(path: &Path) -> std::io::Result<()> {
    match OpenOptions::new().read(true).write(true).open(path)?.sync_all() {
        // Some network drives can't.
        Err(e) if e.kind() == std::io::ErrorKind::Unsupported => Ok(()),
        result => result,
    }
}

pub(crate) fn disk_full(e: &anyhow::Error) -> bool {
    e.chain().any(|e| e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::StorageFull))
}

/// The SHA-256 of a file, in hex.
pub(crate) fn checksum(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut f = File::open(path)?;
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            return Ok(crate::hub::hex(&hasher.finalize()));
        }
        hasher.update(&buf[..n]);
    }
}

fn copy(from: &Path, to: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<()> {
    let (mut from, mut to) = (File::open(from)?, File::create(to)?);
    let mut buf = vec![0u8; 8 << 20];
    let mut done = 0;
    loop {
        ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        let n = from.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        to.write_all(&buf[..n])?;
        done += n as u64;
        progress(done);
    }
}

/// Fills `part` (sized up front) chunk by chunk over parallel connections. `log` lists finished byte
/// ranges, one `start end` pair per line, so an interrupted download resumes where it stopped.
fn fetch_chunks(file: &RemoteFile, part: &Path, log: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(u64)) -> Result<()> {
    let size = file.size;
    let chunks = size.div_ceil(CHUNK) as usize;
    let chunk_len = |i: usize| (size - i as u64 * CHUNK).min(CHUNK);
    let range = |i: usize| (i as u64 * CHUNK, i as u64 * CHUNK + chunk_len(i));
    let finished: Vec<(u64, u64)> = fs::read_to_string(log)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let (a, b) = l.split_once(' ')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .collect();
    let done: Vec<bool> = (0..chunks)
        .map(|i| {
            let (start, end) = range(i);
            finished.iter().any(|&(a, b)| a <= start && end <= b)
        })
        .collect();
    OpenOptions::new().create(true).truncate(false).write(true).open(part)?.set_len(size)?;
    let log_file = OpenOptions::new().create(true).append(true).open(log)?;
    let log_file = Mutex::new(log_file);
    let pending: Vec<usize> = (0..chunks).filter(|&i| !done[i]).collect();
    let downloaded = AtomicU64::new((0..chunks).filter(|&i| done[i]).map(chunk_len).sum());
    let next = AtomicUsize::new(0);
    let failure: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let agent = agent();
    let worker = || -> Result<()> {
        let mut out = OpenOptions::new().write(true).open(part)?;
        while failure.lock().unwrap().is_none() {
            let Some(&i) = pending.get(next.fetch_add(1, Ordering::Relaxed)) else { return Ok(()) };
            let (start, end) = range(i);
            let mut pos = start;
            let mut attempt = 0;
            // Each retry continues from the last byte written.
            while let Err(e) = fetch_range(&agent, file.url, &mut out, &mut pos, end, cancel, &downloaded) {
                if e.is::<SlowConnection>() && !cancel.load(Ordering::Relaxed) {
                    continue;
                }
                if attempt == 8 || cancel.load(Ordering::Relaxed) || disk_full(&e) {
                    return Err(e);
                }
                attempt += 1;
                std::thread::sleep(Duration::from_secs(2 * attempt));
            }
            writeln!(log_file.lock().unwrap(), "{start} {end}")?;
        }
        Ok(())
    };
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..CONNECTIONS.min(pending.len()))
            .map(|_| {
                s.spawn(|| {
                    if let Err(e) = worker() {
                        failure.lock().unwrap().get_or_insert(e);
                    }
                })
            })
            .collect();
        while handles.iter().any(|h| !h.is_finished()) {
            progress(downloaded.load(Ordering::Relaxed));
            std::thread::sleep(Duration::from_millis(100));
        }
    });
    if let Some(e) = failure.into_inner().unwrap() {
        return Err(e);
    }
    if cancel.load(Ordering::Relaxed) {
        bail!("cancelled");
    }
    progress(size);
    Ok(())
}

/// Writes bytes `*pos..end` of `url` into `out` at the same offsets, advancing `*pos` as data lands.
fn fetch_range(
    agent: &ureq::Agent,
    url: &str,
    out: &mut File,
    pos: &mut u64,
    end: u64,
    cancel: &AtomicBool,
    downloaded: &AtomicU64,
) -> Result<()> {
    let resp = request(agent, url).header("Range", &format!("bytes={}-{}", *pos, end - 1)).call().with_context(|| format!("downloading {url}"))?;
    // Small files come whole from servers that don't bother with ranges for them.
    if resp.status() != 206 && !(*pos == 0 && resp.body().content_length() == Some(end)) {
        bail!("{url} does not support ranged downloads (HTTP {})", resp.status());
    }
    out.seek(SeekFrom::Start(*pos))?;
    let mut body = resp.into_body();
    let mut reader = body.as_reader();
    let mut buf = vec![0u8; 256 << 10];
    let (mut window_start, mut window_bytes) = (std::time::Instant::now(), 0u64);
    while *pos < end {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        if window_start.elapsed() >= Duration::from_secs(10) {
            if window_bytes < MIN_BYTES_PER_10S {
                return Err(SlowConnection.into());
            }
            (window_start, window_bytes) = (std::time::Instant::now(), 0);
        }
        let n = reader.read(&mut buf)?;
        if n == 0 {
            bail!("connection closed at byte {} of {url}", *pos);
        }
        let n = n.min((end - *pos) as usize);
        out.write_all(&buf[..n])?;
        *pos += n as u64;
        window_bytes += n as u64;
        downloaded.fetch_add(n as u64, Ordering::Relaxed);
    }
    Ok(())
}
