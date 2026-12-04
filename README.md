# First See, Then Answer

Code and results for the MSc dissertation *First See, Then Answer: Separating video grounding from language priors, and getting the model to watch* (Avik Mitra, University of Edinburgh, 2026), supervised by Dr Laura Sevilla-Lara.

The project measures how much of a vision-language model's accuracy on temporal questions about instructional video comes from the video itself, as opposed to language priors about how such tasks are usually carried out, and then tests several ways of improving the video's contribution.

## Data

All questions are generated from the **COIN** instructional-video dataset
(Tang et al., CVPR 2019). The annotations are downloaded from the public repository

    https://raw.githubusercontent.com/coin-dataset/annotations/master/COIN.json

and the videos are fetched from YouTube by ID with `yt-dlp`. Neither the videos nor
the extracted frames are included in this repository: the videos are third-party
content and the frame cache runs to tens of gigabytes. To rebuild them:

    pip install -r requirements.txt
    python scripts/download_coin.py

This writes to `data/eval/raw/coin/` (path set by `coin_dir` in the config). Videos
that are no longer available on YouTube are skipped, so an exact re-download is not
guaranteed; the video sample is chosen by hashing the video ID against a fixed seed,
so a larger sample is a superset of a smaller one and the item set is stable for
whatever videos are present. For transparency, `video_ids.csv` lists every unique video ID used for this work.

Data directory structure:
data
└── eval
    ├── processed
    └── raw
        └── coin
            ├── annotations
            │   └── COIN.json
            └── videos
                ├── _5rVCxtKaZE.mp4
                ├── _9DAGF1cJK8.mp4
                ├── _9npIqkWGCo.mp4
                ├── _BvZbqzy81o.mp4
                ...

Frames are decoded with `ffmpeg` at run time and cached under `data/`. No frames are
stored in this repository.

## What is included

    run_temporal_experiments.py     experiment runner
    configs/temporal_config.yaml    paths, sampling parameters, model definitions
    src/loaders/                    question generation for the two suites
    src/models/                     frame extraction and one wrapper per model
    src/mitigations/                localisation and prompting arms
    src/evaluation/                 scoring, McNemar tests, result files
    scripts/                        analysis and figure generation
    tests/                          unit tests (149, run with pytest)
    outputs/eval/                   raw model replies, one directory per run
    outputs/eval_clean/             the filtered subset the reported figures use
    figures/                        figures and CSVs reproduced in the dissertation
    logs/                           run logs

`outputs/eval/` holds every reply the models produced, as JSON lines with the raw
text, the parsed answer, whether it was correct, and the frame metadata for that
call. This is the evidence behind every number in the dissertation and is small
enough to include (54 MB). Model weights and decoded frames are not included.

## Reproducing the results

Runs append to a directory named after the model, sampling settings and experiment,
and skip items already present, so a command can be repeated after an interruption.

Baseline and no-video control, both suites:

    python run_temporal_experiments.py --suite action --model qwen \
        --experiment all --max-videos 250 --fps 10 --max-frames 24
    python run_temporal_experiments.py --suite action --model qwen \
        --experiment all --max-videos 250 --no-video
    python run_temporal_experiments.py --suite timed --model qwen \
        --experiment all --max-videos 250

Substitute `--model smolvlm` or `--model gemini` for the other models. API models
need `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` in the environment; the local models
need a CUDA GPU (the reported runs used an 11 GB RTX 2080 Ti, with Qwen3-VL-4B in
4-bit).

Oracle-localisation condition (Chapter 8 'ceiling'):

    python run_temporal_experiments.py --suite action --model qwen \
        --experiment ablation --max-videos 250 --matched-sampling

Mitigation methods, each writing to its own directory:

    for arm in none baselinek cot retrieve selfloc softloc; do
      python run_temporal_experiments.py --suite action --model qwen \
          --experiment step --max-videos 250 --fps 10 --max-frames 24 \
          --mitigation $arm --select-k 8
      python run_temporal_experiments.py --suite action --model qwen \
          --experiment step --max-videos 250 --fps 10 --max-frames 24 \
          --mitigation $arm --select-k 8 --no-video
    done

The `retrieve` arm downloads `google/siglip-base-patch16-224` on first use.

## Regenerating the figures

    python scripts/audit_runs.py --eval-dir outputs/eval
    python scripts/make_clean_set.py
    python scripts/analyze_runs.py       --eval-dir outputs/eval_clean --out-dir figures/v2 --clean
    python scripts/novideo_compare.py    --eval-dir outputs/eval_clean
    python scripts/mitigation_compare.py --eval-dir outputs/eval_clean
    python scripts/arm_compare.py        --eval-dir outputs/eval_clean

`audit_runs.py` reports how many replies in each run were actually scored and flags
runs missing their video or no-video counterpart; it should be run before trusting
any figure. `make_clean_set.py` copies `outputs/eval/` into `outputs/eval_clean/`,
keeping only the three models reported in the dissertation, dropping superseded runs
and de-duplicating repeated rows.

Figures in `figures/v2/` and `figures/mitigation/` are the ones reproduced in the
thesis. `figures/analysis_250_gemini_smol_qwen/` holds an earlier version of the
main analysis and `figures/demo_*/` the single-video walkthrough illustrations.

## Scripts

    download_coin.py        fetch COIN annotations and videos
    analyse_dataset.py      summary statistics of the sampled videos and steps
    audit_runs.py           per-run completeness check
    make_clean_set.py       build the filtered analysis set
    analyze_runs.py         main figures: floors, gains, ablation, position, bias
    novideo_compare.py      paired video vs no-video comparison
    mitigation_compare.py   each mitigation arm's lift over its own no-video floor
    arm_compare.py          paired comparison between mitigation arms
    rescore.py              recompute metrics from stored replies without re-running
    demo_video.py           single-video walkthrough figures

## Tests

    python -m pytest tests -q

The tests cover question generation, frame sampling and masking, answer parsing,
the McNemar implementation and the resume logic. They use synthetic frames and do
not need the dataset or a GPU.
