//! Runs Hugging Face CTC checkpoints (`.safetensors`) that nobody has exported to ONNX, by writing the
//! graph of their network ourselves. Covers wav2vec 2.0 and its relatives (XLS-R, MMS, HuBERT) and w2v-BERT.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use crate::fbank;
use crate::onnx_graph::{Attr, Graph, Value};
use crate::safetensors::{self, Tensor};

/// The checkpoint beside a w2v-BERT one with a second ending for its network, which writes only the backing vocals: copies
/// of the last layers and the output layer, trained on what the layers before them hear. Up to 0.12.0 nothing reads it.
pub const ADLIBS_FILE: &str = "adlibs.safetensors";
/// What its weights' names have before those they are copies of, and the name of what it returns.
pub const ADLIBS: &str = "adlibs";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Net {
    Wav2Vec2,
    Hubert,
    Wav2Vec2Bert,
}

impl Net {
    fn named(architectures: &[String]) -> Result<Net> {
        Ok(match architectures.first().map_or("", String::as_str) {
            "Wav2Vec2ForCTC" => Net::Wav2Vec2,
            "HubertForCTC" => Net::Hubert,
            "Wav2Vec2BertForCTC" => Net::Wav2Vec2Bert,
            "" => bail!("config.json doesn't name the model's architecture"),
            other => bail!("{other} models can't be used. Aligners must be CTC models: Wav2Vec2ForCTC, HubertForCTC or Wav2Vec2BertForCTC"),
        })
    }
}

/// The parts of a checkpoint's `config.json` that shape its network.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(default)]
    architectures: Vec<String>,
    pub vocab_size: usize,
    pub pad_token_id: Option<u32>,
    /// How many frames after it is sung the model marks a letter. Not part of Transformers; whoever trained the
    /// model adds it.
    #[serde(default)]
    ctc_frames_late: usize,
    /// Which version of the model this is, in its maker's words. Not part of Transformers either.
    #[serde(default)]
    model_version: Option<String>,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default = "default_eps")]
    layer_norm_eps: f32,
    hidden_act: String,
    #[serde(default)]
    add_adapter: bool,
    // wav2vec 2.0 and HuBERT
    #[serde(default)]
    conv_stride: Vec<i64>,
    #[serde(default)]
    feat_extract_norm: String,
    #[serde(default)]
    feat_extract_activation: String,
    #[serde(default)]
    do_stable_layer_norm: bool,
    #[serde(default)]
    num_conv_pos_embedding_groups: i64,
    #[serde(default)]
    conv_pos_batch_norm: bool,
    // w2v-BERT
    #[serde(default)]
    position_embeddings_type: Option<String>,
    #[serde(default)]
    left_max_position_embeddings: i64,
    #[serde(default)]
    right_max_position_embeddings: i64,
    #[serde(default)]
    use_intermediate_ffn_before_adapter: bool,
}

fn default_eps() -> f32 {
    1e-5
}

impl Config {
    pub fn parse(json: &str) -> Result<Self> {
        // Other architectures have other settings, and their name says more than the ones missing.
        #[derive(Deserialize)]
        struct Named {
            #[serde(default)]
            architectures: Vec<String>,
        }
        let unlike = "config.json doesn't describe a speech recognition model";
        Net::named(&serde_json::from_str::<Named>(json).context(unlike)?.architectures)?;
        serde_json::from_str(json).context(unlike)
    }

    /// Frames the model marks letters after they are sung.
    pub fn late(&self) -> Result<usize> {
        ensure!(self.ctc_frames_late <= 25, "the model can't be {} frames late", self.ctc_frames_late);
        Ok(self.ctc_frames_late)
    }

    /// Its version, if it is short enough to go in a name.
    pub fn version(&self) -> Option<&str> {
        self.model_version.as_deref().map(str::trim).filter(|v| (1..=20).contains(&v.chars().count()) && !v.contains(char::is_control))
    }

    /// The network this describes, or why we can't run it.
    pub fn net(&self) -> Result<Net> {
        let net = Net::named(&self.architectures)?;
        ensure!(!self.add_adapter && !self.use_intermediate_ffn_before_adapter, "models with an adapter after the encoder aren't supported");
        ensure!(self.num_attention_heads > 0 && self.hidden_size.is_multiple_of(self.num_attention_heads), "the model's attention heads don't fit its size");
        ensure!(self.left_max_position_embeddings >= 0 && self.right_max_position_embeddings >= 0 && self.conv_stride.iter().all(|&s| s > 0), "the model's settings make no sense");
        if net == Net::Wav2Vec2Bert {
            let positions = self.position_embeddings_type.as_deref().unwrap_or("none");
            ensure!(positions == "relative_key", "w2v-BERT with '{positions}' positions isn't supported");
        } else {
            ensure!(!self.conv_pos_batch_norm, "HuBERT with batch-normalized positions isn't supported");
            let hop = self.conv_stride.iter().fold(1i64, |hop, &s| hop.saturating_mul(s));
            ensure!(hop == crate::aligner::HOP as i64, "the model gives a frame every {hop} samples; {} are needed", crate::aligner::HOP);
        }
        Ok(net)
    }
}

/// Whether we can run the network `config` describes with these weights, or why not.
pub fn check(config: &Config, weights: HashMap<String, Tensor>) -> Result<()> {
    build(config, Graph::new(weights), crate::aligner::INPUT).map(drop)
}

/// Writes the graph for the checkpoint in `dir`, for inputs of `samples` samples, and returns its path.
pub fn prepare(dir: &Path, weights: &[&str], samples: usize) -> Result<PathBuf> {
    let config = Config::parse(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let graph = build(&config, Graph::new(safetensors::tensors(dir, weights)?), samples)?;
    let out = dir.join("generated.onnx");
    // Another window may be writing the same file.
    let tmp = dir.join(format!("generated.{}.tmp", std::process::id()));
    std::fs::write(&tmp, graph)?;
    std::fs::rename(&tmp, &out)?;
    Ok(out)
}

fn build(config: &Config, graph: Graph, samples: usize) -> Result<Vec<u8>> {
    let net = config.net()?;
    let mut b = Builder { g: graph, c: config, prefix: if net == Net::Hubert { "hubert" } else { "wav2vec2" } };
    match net {
        Net::Wav2Vec2 | Net::Hubert => {
            let (hidden, frames) = b.wav2vec2(samples)?;
            b.finish(hidden, None, ("audio", &[1, samples]), frames)
        }
        Net::Wav2Vec2Bert => {
            b.prefix = "wav2vec2_bert";
            let frames = fbank::frames(samples);
            let (hidden, adlibs) = b.wav2vec2_bert(frames)?;
            b.finish(hidden, adlibs, ("features", &[1, frames, fbank::MELS * fbank::STRIDE]), frames)
        }
    }
}

struct Builder<'a> {
    g: Graph,
    c: &'a Config,
    prefix: &'static str,
}

impl Builder<'_> {
    fn finish(mut self, hidden: Value, adlibs: Option<Value>, input: (&str, &[usize]), frames: usize) -> Result<Vec<u8>> {
        let shape = [1, frames, self.c.vocab_size];
        let logits = self.dense(&hidden, "lm_head")?;
        let adlibs = adlibs.map(|hidden| self.dense(&hidden, &format!("{ADLIBS}.lm_head"))).transpose()?;
        let mut outputs = vec![(("logits", &shape[..]), logits.as_str())];
        outputs.extend(adlibs.as_deref().map(|adlibs| ((ADLIBS, &shape[..]), adlibs)));
        Ok(self.g.finish(input, &outputs))
    }

    fn weight(&mut self, name: &str) -> Result<Value> {
        self.g.weight(name)
    }

    /// The width of a convolution's filters.
    fn kernel(&self, weight: &str) -> Result<usize> {
        self.g.shape(weight)?.get(2).copied().filter(|&k| k > 0).with_context(|| format!("'{weight}' isn't a convolution"))
    }

    fn add(&mut self, a: &str, b: &str) -> Value {
        self.g.op("Add", &[a, b], &[])
    }

    fn scale(&mut self, x: &str, by: f32) -> Value {
        let by = self.g.float(by);
        self.g.op("Mul", &[x, &by], &[])
    }

    fn transpose(&mut self, x: &str, perm: &[i64]) -> Value {
        self.g.op("Transpose", &[x], &[Attr::Ints("perm", perm)])
    }

    fn reshape(&mut self, x: &str, to: &[i64]) -> Value {
        let to = self.g.ints(&[to.len()], to);
        self.g.op("Reshape", &[x, &to], &[])
    }

    /// `torch.nn.Linear`, which stores its matrix as (out, in).
    fn dense(&mut self, x: &str, name: &str) -> Result<Value> {
        let w = self.weight(&format!("{name}.weight"))?;
        let w = self.transpose(&w, &[1, 0]);
        let y = self.g.op("MatMul", &[x, &w], &[]);
        let bias = format!("{name}.bias");
        if !self.g.has(&bias) {
            return Ok(y);
        }
        let b = self.weight(&bias)?;
        Ok(self.add(&y, &b))
    }

    fn norm(&mut self, x: &str, name: &str) -> Result<Value> {
        let (w, b) = (self.weight(&format!("{name}.weight"))?, self.weight(&format!("{name}.bias"))?);
        Ok(self.g.op("LayerNormalization", &[x, &w, &b], &[Attr::Int("axis", -1), Attr::Float("epsilon", self.c.layer_norm_eps)]))
    }

    fn activate(&mut self, x: &str, how: &str) -> Result<Value> {
        Ok(match how {
            "gelu" => {
                // The spelling ONNX Runtime fuses into one Gelu.
                let root = self.g.float(std::f32::consts::SQRT_2);
                let one = self.g.float(1.0);
                let half = self.g.float(0.5);
                let y = self.g.op("Div", &[x, &root], &[]);
                let y = self.g.op("Erf", &[&y], &[]);
                let y = self.add(&y, &one);
                let y = self.g.op("Mul", &[x, &y], &[]);
                self.g.op("Mul", &[&y, &half], &[])
            }
            "swish" | "silu" => {
                let gate = self.g.op("Sigmoid", &[x], &[]);
                self.g.op("Mul", &[x, &gate], &[])
            }
            "relu" => self.g.op("Relu", &[x], &[]),
            other => bail!("the activation '{other}' isn't supported"),
        })
    }

    fn heads(&mut self, x: &str) -> Value {
        let (h, d) = (self.c.num_attention_heads as i64, self.c.hidden_size as i64);
        let y = self.reshape(x, &[1, -1, h, d / h]);
        self.transpose(&y, &[0, 2, 1, 3])
    }

    /// Attention scores times values, merged back into one vector per frame.
    fn attend(&mut self, scores: &str, v: &str) -> Value {
        let p = self.g.op("Softmax", &[scores], &[Attr::Int("axis", -1)]);
        let y = self.g.op("MatMul", &[&p, v], &[]);
        let y = self.transpose(&y, &[0, 2, 1, 3]);
        self.reshape(&y, &[1, -1, self.c.hidden_size as i64])
    }

    fn head_scale(&self) -> f32 {
        1.0 / ((self.c.hidden_size / self.c.num_attention_heads) as f32).sqrt()
    }

    /// Returns the encoder's output and its length in frames.
    fn wav2vec2(&mut self, samples: usize) -> Result<(Value, usize)> {
        let p = self.prefix;
        let c = self.c;
        let mut x = self.reshape("audio", &[1, 1, -1]);
        let mut frames = samples;
        for (i, &stride) in c.conv_stride.iter().enumerate() {
            let layer = format!("{p}.feature_extractor.conv_layers.{i}");
            let w = self.weight(&format!("{layer}.conv.weight"))?;
            let kernel = self.kernel(&format!("{layer}.conv.weight"))?;
            let bias = format!("{layer}.conv.bias");
            let bias = if self.g.has(&bias) { Some(self.weight(&bias)?) } else { None };
            let inputs: Vec<&str> = [x.as_str(), &w].into_iter().chain(bias.as_deref()).collect();
            x = self.g.op("Conv", &inputs, &[Attr::Ints("strides", &[stride]), Attr::Ints("kernel_shape", &[kernel as i64])]);
            frames = (frames.checked_sub(kernel).context("the audio window is shorter than the model's first filter")?) / stride as usize + 1;
            let norm = format!("{layer}.layer_norm");
            match c.feat_extract_norm.as_str() {
                "layer" => {
                    let y = self.transpose(&x, &[0, 2, 1]);
                    let y = self.norm(&y, &norm)?;
                    x = self.transpose(&y, &[0, 2, 1]);
                }
                // One group per channel, which is instance normalization.
                "group" if i == 0 => {
                    let (w, b) = (self.weight(&format!("{norm}.weight"))?, self.weight(&format!("{norm}.bias"))?);
                    x = self.g.op("InstanceNormalization", &[&x, &w, &b], &[Attr::Float("epsilon", 1e-5)]);
                }
                "group" => {}
                other => bail!("the feature norm '{other}' isn't supported"),
            }
            x = self.activate(&x, &c.feat_extract_activation)?;
        }
        let x = self.transpose(&x, &[0, 2, 1]);
        let x = self.norm(&x, &format!("{p}.feature_projection.layer_norm"))?;
        // Models whose features already have the encoder's width skip the projection.
        let projection = format!("{p}.feature_projection.projection");
        let x = if self.g.has(&format!("{projection}.weight")) { self.dense(&x, &projection)? } else { x };
        let positions = self.conv_positions(&x)?;
        let mut x = self.add(&x, &positions);
        let encoder_norm = format!("{p}.encoder.layer_norm");
        if !c.do_stable_layer_norm {
            x = self.norm(&x, &encoder_norm)?;
        }
        for i in 0..c.num_hidden_layers {
            x = self.wav2vec2_layer(&x, &format!("{p}.encoder.layers.{i}"))?;
        }
        if c.do_stable_layer_norm {
            x = self.norm(&x, &encoder_norm)?;
        }
        Ok((x, frames))
    }

    /// Relative positions from a wide grouped convolution, stored weight-normalized.
    fn conv_positions(&mut self, x: &str) -> Result<Value> {
        let conv = format!("{}.encoder.pos_conv_embed.conv", self.prefix);
        // PyTorch renamed these in 2.0.
        let new = format!("{conv}.parametrizations.weight.original");
        let (g, v) = if self.g.has(&format!("{new}0")) { (format!("{new}0"), format!("{new}1")) } else { (format!("{conv}.weight_g"), format!("{conv}.weight_v")) };
        let kernel = self.kernel(&v)? as i64;
        let (g, v, bias) = (self.weight(&g)?, self.weight(&v)?, self.weight(&format!("{conv}.bias"))?);
        let length = self.g.op("ReduceL2", &[&v], &[Attr::Ints("axes", &[0, 1]), Attr::Int("keepdims", 1)]);
        let w = self.g.op("Div", &[&v, &length], &[]);
        let w = self.g.op("Mul", &[&w, &g], &[]);
        let y = self.transpose(x, &[0, 2, 1]);
        // An even kernel would give one frame too many, which the model drops from the end.
        let pads = [kernel / 2, kernel / 2 - i64::from(kernel % 2 == 0)];
        let attrs = [Attr::Ints("pads", &pads), Attr::Ints("kernel_shape", &[kernel]), Attr::Int("group", self.c.num_conv_pos_embedding_groups)];
        let y = self.g.op("Conv", &[&y, &w, &bias], &attrs);
        let y = self.activate(&y, &self.c.feat_extract_activation)?;
        Ok(self.transpose(&y, &[0, 2, 1]))
    }

    fn wav2vec2_layer(&mut self, x: &str, layer: &str) -> Result<Value> {
        let stable = self.c.do_stable_layer_norm;
        let (first, last) = (format!("{layer}.layer_norm"), format!("{layer}.final_layer_norm"));
        let h = if stable { self.norm(x, &first)? } else { x.to_string() };
        let project = |b: &mut Self, which: &str| -> Result<Value> {
            let y = b.dense(&h, &format!("{layer}.attention.{which}"))?;
            Ok(b.heads(&y))
        };
        let (q, k, v) = (project(self, "q_proj")?, project(self, "k_proj")?, project(self, "v_proj")?);
        let k = self.transpose(&k, &[0, 1, 3, 2]);
        let scores = self.g.op("MatMul", &[&q, &k], &[]);
        let scores = self.scale(&scores, self.head_scale());
        let y = self.attend(&scores, &v);
        let y = self.dense(&y, &format!("{layer}.attention.out_proj"))?;
        let mut x = self.add(x, &y);
        if !stable {
            x = self.norm(&x, &first)?;
        }
        let h = if stable { self.norm(&x, &last)? } else { x.clone() };
        let y = self.dense(&h, &format!("{layer}.feed_forward.intermediate_dense"))?;
        let y = self.activate(&y, &self.c.hidden_act)?;
        let y = self.dense(&y, &format!("{layer}.feed_forward.output_dense"))?;
        let mut x = self.add(&x, &y);
        // MMS models carry a small per-language bottleneck in every layer.
        let adapter = format!("{layer}.adapter_layer");
        if stable && self.g.has(&format!("{adapter}.norm.weight")) {
            let y = self.norm(&x, &format!("{adapter}.norm"))?;
            let y = self.dense(&y, &format!("{adapter}.linear_1"))?;
            let y = self.activate(&y, "relu")?;
            let y = self.dense(&y, &format!("{adapter}.linear_2"))?;
            x = self.add(&x, &y);
        }
        if stable { Ok(x) } else { self.norm(&x, &last) }
    }

    /// Returns the encoder's output, and that of its second ending if it has one.
    fn wav2vec2_bert(&mut self, frames: usize) -> Result<(Value, Option<Value>)> {
        let p = self.prefix;
        let x = self.norm("features", &format!("{p}.feature_projection.layer_norm"))?;
        let mut x = self.dense(&x, &format!("{p}.feature_projection.projection"))?;
        // Which learned offset applies between every two frames, shared by all layers and heads.
        let (left, right) = (self.c.left_max_position_embeddings, self.c.right_max_position_embeddings);
        let n = frames as i64;
        let offsets: Vec<i64> = (0..n).flat_map(|q| (0..n).map(move |k| (k - q).clamp(-left, right) + left)).collect();
        let offsets = self.g.ints(&[1, 1, frames, frames], &offsets);
        let every_head = self.g.ints(&[4], &[1, self.c.num_attention_heads as i64, n, n]);
        let offsets = self.g.op("Expand", &[&offsets, &every_head], &[]);
        let mut adlibs: Option<Value> = None;
        for i in 0..self.c.num_hidden_layers {
            let layer = format!("{p}.encoder.layers.{i}");
            let other = format!("{ADLIBS}.{layer}");
            if adlibs.is_some() || self.g.has(&format!("{other}.final_layer_norm.weight")) {
                adlibs = Some(self.conformer_layer(adlibs.as_ref().unwrap_or(&x), &other, &offsets)?);
            }
            x = self.conformer_layer(&x, &layer, &offsets)?;
        }
        Ok((x, adlibs))
    }

    fn conformer_layer(&mut self, x: &str, layer: &str, offsets: &str) -> Result<Value> {
        let x = self.half_step(x, layer, "ffn1")?;
        let h = self.norm(&x, &format!("{layer}.self_attn_layer_norm"))?;
        let project = |b: &mut Self, which: &str| -> Result<Value> {
            let y = b.dense(&h, &format!("{layer}.self_attn.linear_{which}"))?;
            Ok(b.heads(&y))
        };
        let (q, k, v) = (project(self, "q")?, project(self, "k")?, project(self, "v")?);
        let k = self.transpose(&k, &[0, 1, 3, 2]);
        let content = self.g.op("MatMul", &[&q, &k], &[]);
        // Scoring each query against the few distinct offsets and picking from those needs far less memory
        // than an embedding for every pair of frames.
        let embedding = self.weight(&format!("{layer}.self_attn.distance_embedding.weight"))?;
        let embedding = self.transpose(&embedding, &[1, 0]);
        let by_offset = self.g.op("MatMul", &[&q, &embedding], &[]);
        let position = self.g.op("GatherElements", &[&by_offset, offsets], &[Attr::Int("axis", 3)]);
        let scores = self.add(&content, &position);
        let scores = self.scale(&scores, self.head_scale());
        let y = self.attend(&scores, &v);
        let y = self.dense(&y, &format!("{layer}.self_attn.linear_out"))?;
        let x = self.add(&x, &y);
        let y = self.conv_module(&x, &format!("{layer}.conv_module"))?;
        let x = self.add(&x, &y);
        let x = self.half_step(&x, layer, "ffn2")?;
        self.norm(&x, &format!("{layer}.final_layer_norm"))
    }

    /// A feed-forward block that counts for half.
    fn half_step(&mut self, x: &str, layer: &str, block: &str) -> Result<Value> {
        let y = self.norm(x, &format!("{layer}.{block}_layer_norm"))?;
        let y = self.dense(&y, &format!("{layer}.{block}.intermediate_dense"))?;
        let y = self.activate(&y, &self.c.hidden_act)?;
        let y = self.dense(&y, &format!("{layer}.{block}.output_dense"))?;
        let y = self.scale(&y, 0.5);
        Ok(self.add(x, &y))
    }

    fn conv_module(&mut self, x: &str, module: &str) -> Result<Value> {
        let y = self.norm(x, &format!("{module}.layer_norm"))?;
        let y = self.transpose(&y, &[0, 2, 1]);
        let w = self.weight(&format!("{module}.pointwise_conv1.weight"))?;
        let y = self.g.op("Conv", &[&y, &w], &[]);
        // Half of the channels gate the other half.
        let d = self.c.hidden_size as i64;
        let (zero, mid, end, axis) = (self.g.ints(&[1], &[0]), self.g.ints(&[1], &[d]), self.g.ints(&[1], &[2 * d]), self.g.ints(&[1], &[1]));
        let value = self.g.op("Slice", &[&y, &zero, &mid, &axis], &[]);
        let gate = self.g.op("Slice", &[&y, &mid, &end, &axis], &[]);
        let gate = self.g.op("Sigmoid", &[&gate], &[]);
        let y = self.g.op("Mul", &[&value, &gate], &[]);
        let depthwise = format!("{module}.depthwise_conv.weight");
        let kernel = self.kernel(&depthwise)? as i64;
        let w = self.weight(&depthwise)?;
        // The kernel only looks back.
        let y = self.g.op("Conv", &[&y, &w], &[Attr::Ints("pads", &[kernel - 1, 0]), Attr::Ints("kernel_shape", &[kernel]), Attr::Int("group", d)]);
        let y = self.transpose(&y, &[0, 2, 1]);
        let y = self.norm(&y, &format!("{module}.depthwise_layer_norm"))?;
        let y = self.activate(&y, &self.c.hidden_act)?;
        let y = self.transpose(&y, &[0, 2, 1]);
        let w = self.weight(&format!("{module}.pointwise_conv2.weight"))?;
        let y = self.g.op("Conv", &[&y, &w], &[]);
        Ok(self.transpose(&y, &[0, 2, 1]))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::engine::{self, Device};

    /// Writes a checkpoint whose weights are all different and small.
    pub(crate) fn checkpoint(path: &Path, weights: &[(String, Vec<usize>)], first: usize) {
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        for (name, shape) in weights {
            let start = data.len();
            data.extend((0..shape.iter().product()).flat_map(|i: usize| (((i * 7 + first) % 11) as f32 / 10.0 - 0.4).to_le_bytes()));
            header.insert(name.clone(), serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }));
        }
        let header = serde_json::to_vec(&header).unwrap();
        std::fs::write(path, [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat()).unwrap();
    }

    /// Writes the smallest w2v-BERT that scores `vocab` characters into `dir`. Returns what the second ending has to hold.
    pub(crate) fn tiny_model(dir: &Path, vocab: usize) -> Vec<(String, Vec<usize>)> {
        const D: usize = 4;
        std::fs::create_dir_all(dir).unwrap();
        let config = serde_json::json!({
            "architectures": ["Wav2Vec2BertForCTC"], "vocab_size": vocab, "hidden_size": D, "num_hidden_layers": 2, "num_attention_heads": 2, "hidden_act": "swish",
            "position_embeddings_type": "relative_key", "left_max_position_embeddings": 2, "right_max_position_embeddings": 1
        });
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let named = |name: &str, shape: &[usize]| (name.to_string(), shape.to_vec());
        let norm = |name: &str, d| [named(&format!("{name}.weight"), &[d]), named(&format!("{name}.bias"), &[d])];
        let dense = |name: &str, from, to| [named(&format!("{name}.weight"), &[to, from]), named(&format!("{name}.bias"), &[to])];
        let layer = |i: usize| {
            let l = format!("wav2vec2_bert.encoder.layers.{i}");
            let mut all = Vec::new();
            for n in ["ffn1_layer_norm", "self_attn_layer_norm", "conv_module.layer_norm", "conv_module.depthwise_layer_norm", "ffn2_layer_norm", "final_layer_norm"] {
                all.extend(norm(&format!("{l}.{n}"), D));
            }
            for f in ["ffn1", "ffn2"] {
                all.extend(dense(&format!("{l}.{f}.intermediate_dense"), D, 2 * D));
                all.extend(dense(&format!("{l}.{f}.output_dense"), 2 * D, D));
            }
            for which in ["q", "k", "v", "out"] {
                all.extend(dense(&format!("{l}.self_attn.linear_{which}"), D, D));
            }
            all.push(named(&format!("{l}.self_attn.distance_embedding.weight"), &[4, D / 2]));
            all.push(named(&format!("{l}.conv_module.pointwise_conv1.weight"), &[2 * D, D, 1]));
            all.push(named(&format!("{l}.conv_module.depthwise_conv.weight"), &[D, 1, 3]));
            all.push(named(&format!("{l}.conv_module.pointwise_conv2.weight"), &[D, D, 1]));
            all
        };
        let features = fbank::MELS * fbank::STRIDE;
        let mut main: Vec<_> = norm("wav2vec2_bert.feature_projection.layer_norm", features).into();
        main.extend(dense("wav2vec2_bert.feature_projection.projection", features, D));
        main.extend((0..2).flat_map(layer).chain(dense("lm_head", D, vocab)));
        checkpoint(&dir.join("model.safetensors"), &main, 0);
        layer(1).into_iter().chain(dense("lm_head", D, vocab)).map(|(name, shape)| (format!("{ADLIBS}.{name}"), shape)).collect()
    }

    #[test]
    fn a_second_ending_goes_on_from_the_layers_it_shares() {
        let dir = std::env::temp_dir().join(format!("soloveyko-native-{}", std::process::id()));
        let ending = tiny_model(&dir, 5);
        const SAMPLES: usize = 16_000;
        let features = fbank::MELS * fbank::STRIDE;
        let frames = fbank::frames(SAMPLES);
        let sound: Vec<f32> = (0..frames * features).map(|i| ((i * 13) % 17) as f32 / 17.0 - 0.5).collect();
        let env = engine::environment().unwrap();
        let run = |files: &[&str]| -> Vec<(String, Vec<f32>)> {
            let (mut session, _) = engine::load(&env, &prepare(&dir, files, SAMPLES).unwrap(), Device::Cpu).unwrap();
            let names: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
            let input = ort::value::TensorRef::from_array_view(([1, frames, features], &sound[..])).unwrap();
            let outputs = session.run(ort::inputs![input]).unwrap();
            names.into_iter().enumerate().map(|(n, name)| (name, outputs[n].try_extract_tensor::<f32>().unwrap().1.to_vec())).collect()
        };
        let close = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4);

        let alone = run(&["model.safetensors"]);
        assert_eq!(alone.len(), 1);
        // The same weights end the same way, others don't, and neither changes what the lead's ending says.
        for (first, same) in [(0, true), (3, false)] {
            checkpoint(&dir.join(ADLIBS_FILE), &ending, first);
            let both = run(&["model.safetensors", ADLIBS_FILE]);
            assert_eq!([&*both[0].0, &*both[1].0], ["logits", ADLIBS]);
            assert!(close(&both[0].1, &alone[0].1));
            assert_eq!(close(&both[1].1, &alone[0].1), same);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_checkpoint_can_say_how_late_it_is() {
        let late = |extra: &str| Config::parse(&format!(r#"{{"architectures": ["Wav2Vec2BertForCTC"], "vocab_size": 32, "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2, "hidden_act": "swish"{extra}}}"#)).unwrap().late();
        assert_eq!(late("").unwrap(), 0);
        assert_eq!(late(r#", "ctc_frames_late": 2"#).unwrap(), 2);
        assert!(late(r#", "ctc_frames_late": 900"#).is_err());
    }
}
