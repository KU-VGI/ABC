# When Seeing Overrides Hearing: Mitigating Visual Dominance and Cross-Modal Hallucination in Audio-Visual LLMs

<p align="center">
  <a href="https://ku-vgi.github.io/ABC/"><img src="https://img.shields.io/badge/Project-Page-2563eb?logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.21914"><img src="https://img.shields.io/badge/arXiv-2612.21914-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2612.21914"><img src="https://img.shields.io/badge/Paper-PDF-red?logo=adobeacrobatreader&logoColor=white" alt="Paper (PDF)"></a>
</p>

**ABC (Attention Balancing and Cross-Modal Correction)** is a training-free decoding framework for audio-visual LLMs.
It reduces cross-modal hallucination, where one modality wrongly drives the answer about the other.

<p align="center"><img src="assets/figure.png" width="100%"></p>

- **Inter-Modality Attention Balancing (IAB)** shifts the visual keys towards the audio keys in deep layers to reduce the visual-audio attention imbalance.
- **Selective Cross-Modal Correction (SCMC)** uses instruction-conditioned modality relevance and branch confidence to restore target-modality evidence and suppress non-target-modality interference during decoding.

## Setup

We support [VideoLLaMA2-AV](https://github.com/DAMO-NLP-SG/VideoLLaMA2/tree/audio_visual) and [video-SALMONN 2+](https://github.com/bytedance/video-SALMONN-2).
`setup.sh` clones the official code into `third_party/`.

```bash
# VideoLLaMA2-AV
bash VideoLLaMA2/setup.sh
pip install -r third_party/VideoLLaMA2/requirements.txt

# video-SALMONN 2+
bash video-SALMONN2plus/setup.sh
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install transformers==4.51.3 tokenizers==0.21.0 accelerate==1.7.0 decord==0.6.0 torchcodec==0.4.0 \
            liger_kernel==0.5.10 peft==0.15.2 numpy==1.24.4 tqdm
```

Use a separate environment for each model. `ffmpeg` is required.

## Data

- **MMA-Bench**: follow the [official instructions](https://github.com/cskyl/MMA-Bench) to get `mma_bench_va_alignment.jsonl` and the processed clips.
- **AVHBench**: download it from the [official repository](https://github.com/kaist-ami/AVHBench) (`QA.json` and `videos/`).

## Evaluation

```bash
# MMA-Bench
MMA_QUESTIONS=/path/to/mma_bench_va_alignment.jsonl MMA_VIDEOS=/path/to/clips \
bash VideoLLaMA2/run_mmabench.sh

# AVHBench
AVH_DIR=/path/to/AVHBench bash VideoLLaMA2/run_avhbench.sh
```

For video-SALMONN 2+, replace `VideoLLaMA2` with `video-SALMONN2plus`.
The model answers are saved as JSONL files in `results/`.

## Citation

```bibtex
@misc{lee2026seeingoverrideshearingmitigating,
      title={When Seeing Overrides Hearing: Mitigating Visual Dominance and Cross-Modal Hallucination in Audio-Visual LLMs},
      author={Jung-Yeon Lee and Jae-Ho Lee and Gyeong-Moon Park},
      year={2026},
      eprint={2612.21914},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.21914},
}
```

## License

Apache License 2.0
