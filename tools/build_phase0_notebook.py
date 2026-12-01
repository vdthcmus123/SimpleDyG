"""Build notebooks/SimpleDyG_Phase0_2GPU.ipynb and notebooks/SimpleDyG_Phase0_Data.zip.

Phase 0 = measure the real cost of SimpleDyG on Hepth and MMConv (1 seed) and save the
predictions so RE-Eval can be computed on them. Reuses the environment / source-pinning /
dual-GPU / resume cells of SimpleDyG_Completion_2GPU.ipynb; the runtime is the 100-run runtime
plus the minimal patch in tools/phase0_runtime_patch.py.

Usage (repo root):
    python tools/build_phase0_notebook.py <author_repo_checkout_at_fa0dc82>
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from phase0_runtime_patch import BASE_SHA, patch  # noqa: E402

AUTHOR_COMMIT = "fa0dc82587d8ce787345a0379f65a0dcf5d9d9ff"
DATA_FILES = [
    *(f"resources/hepth/11/{s}.link_prediction" for s in ("train", "val", "val_gt", "test", "test_gt")),
    *(f"resources/dialog/15/{s}.link_prediction" for s in ("train", "val", "val_gt", "test", "test_gt")),
    "vocabs/hepth/11/vocab.json", "vocabs/dialog/15/vocab.json",
    "all_data/hepth/11/ml_hepth.csv", "all_data/dialog/15/ml_dialog.csv",
]


def cell(kind, source):
    c = dict(cell_type=kind, id=uuid.uuid4().hex[:8], metadata={}, source=source)
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


INTRO = """# SimpleDyG – Phase 0: đo chi phí trên Hepth và MMConv + lưu dự đoán cho RE-Eval (2×T4)

Notebook thuộc **Phase 0** của đề xuất `reports/DE_XUAT_HUONG_NGHIEN_CUU.md`. Hai mục tiêu:
1. **Đo chi phí thật** (giây/epoch, số epoch tới early stopping, VRAM) của SimpleDyG trên **Hepth** và **MMConv** – hai dataset của paper chưa chạy ở các vòng trước – để hiệu chỉnh bảng ngân sách §6.5.
2. **Lưu file dự đoán** (`runs/*/test_predictions.jsonl`) để tính RE-Eval (repeat/explore, collapse) – vòng 2–3 trước đây chỉ giữ bảng tóm tắt.

| `EXPERIMENT` | Nội dung | Số run | Ghi chú |
|---|---|---|---|
| `"phase0_cost"` | SimpleDyG `full`, protocol `corrected`, seed 0, Hepth + MMConv | 2 (mỗi GPU 1 run) | mặc định |
| `"phase0_compat"` | như trên nhưng protocol `author_compat` (để đối chiếu số paper) | 2 | có thể chạy ở notebook thứ hai song song |
| `"phase0_temporal"` | MMConv `same_time` + `no_time`, `corrected`, seed 0 | 2 | kiểm tra nhanh nghi vấn MMConv: paper báo no_time .260 > full .184, trong khi một tập hằng phổ biến đã đạt NDCG@5 ≈ .24 |
| `"smoke"` | kiểm tra đường chạy, dữ liệu cắt nhỏ | 2 | vài phút, không dùng kết luận |

**Input cần Add trên Kaggle**
1. `SimpleDyG_Kaggle_2GPU_Inputs.zip` – source + dữ liệu UCI/ML đã pin (như các vòng trước).
2. `SimpleDyG_Phase0_Data.zip` – dữ liệu Hepth/MMConv lấy từ repo tác giả tại commit `fa0dc82`, có SHA-256. Không có file này mà Internet bật thì notebook tự clone đúng commit và kiểm tra checksum.

**Sai khác so với tác giả cần ghi trong báo cáo.** Tác giả khởi tạo embedding node của Hepth bằng word2vec của abstract (`node_features.npy`), file này **không có trong repo công khai** → Hepth ở đây là bản *không đặc trưng* (embedding khởi tạo ngẫu nhiên). MMConv có split khác (train ≤ T−4, val = T−2, test = T) – runtime được vá đúng theo `csv2resources.py` của tác giả.

Chọn **GPU T4 x2**, Internet bật, đặt `EXPERIMENT`, Run All. Cuối notebook có `simpledyg_phase0_re_eval.zip` (RE-Eval + bảng chi phí) và `resume_snapshot.zip`.
"""

SETTINGS = """# ====== CHỌN THÍ NGHIỆM ======
EXPERIMENT = "phase0_cost"          # "phase0_cost" | "phase0_compat" | "phase0_temporal" | "smoke"

EXPERIMENTS = {
    "phase0_cost": dict(PROFILE="paper", PROTOCOL_OVERRIDE="corrected", DATASETS_OVERRIDE=["dialog", "hepth"],
                        SEEDS_OVERRIDE=[0], BASELINE_MODELS=[], VARIANTS=["full"], EXTRA_CONFIG={}),
    "phase0_compat": dict(PROFILE="paper", PROTOCOL_OVERRIDE="author_compat", DATASETS_OVERRIDE=["dialog", "hepth"],
                          SEEDS_OVERRIDE=[0], BASELINE_MODELS=[], VARIANTS=["full"], EXTRA_CONFIG={}),
    "phase0_temporal": dict(PROFILE="paper", PROTOCOL_OVERRIDE="corrected", DATASETS_OVERRIDE=["dialog"],
                            SEEDS_OVERRIDE=[0], BASELINE_MODELS=[], VARIANTS=["same_time", "no_time"], EXTRA_CONFIG={}),
    "smoke": dict(PROFILE="smoke", PROTOCOL_OVERRIDE=None, DATASETS_OVERRIDE=["dialog", "hepth"],
                  SEEDS_OVERRIDE=[0], BASELINE_MODELS=[], VARIANTS=["full"], EXTRA_CONFIG={}),
}
if EXPERIMENT not in EXPERIMENTS:
    raise ValueError("EXPERIMENT phải là một trong " + str(list(EXPERIMENTS)))
globals().update(EXPERIMENTS[EXPERIMENT])
print("EXPERIMENT:", EXPERIMENT, EXPERIMENTS[EXPERIMENT])

GPU_IDS = [0, 1]
SESSION_HOURS = 10.5
CHECKPOINT_SECONDS = 300
WORKER_CPU_THREADS = 2
SNAPSHOT_INCLUDE_COMPLETED_BEST = False   # Phase 0 chỉ cần dự đoán + thời gian, không cần best.pt trong ZIP

RESUME = False
RESUME_FROM = ""
OFFLINE = False
INSTALL_DEPENDENCIES = True
AUTHOR_ROOT_OVERRIDE = ""
DYGLIB_ROOT_OVERRIDE = ""
INPUT_BUNDLE_OVERRIDE = ""
PHASE0_DATA_OVERRIDE = ""            # đường dẫn SimpleDyG_Phase0_Data.zip nếu không tự tìm được
"""

DATA_CELL = """# Dữ liệu Hepth / MMConv (repo tác giả @ fa0dc82), kiểm tra SHA-256 trước khi dùng.
import shutil
PHASE0_MANIFEST = __MANIFEST__
phase0_zip = [Path(PHASE0_DATA_OVERRIDE)] if PHASE0_DATA_OVERRIDE else (
    list(INPUT.rglob("SimpleDyG_Phase0_Data.zip")) if INPUT.exists() else [])
source_root = None
if phase0_zip:
    source_root = WORK / "phase0_data"
    with zipfile.ZipFile(phase0_zip[0]) as archive:
        for info in archive.infolist():
            if not (source_root / info.filename).resolve().is_relative_to(source_root.resolve()):
                raise ValueError("ZIP chứa đường dẫn vượt ngoài thư mục")
        archive.extractall(source_root)
    print("Phase 0 data:", phase0_zip[0])
else:
    if OFFLINE:
        raise FileNotFoundError("Offline: Add Input SimpleDyG_Phase0_Data.zip")
    source_root = WORK / "author_full"
    if not source_root.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout",
                        "https://github.com/YuxiaWu/SimpleDyG.git", str(source_root)], check=True)
    subprocess.run(["git", "-C", str(source_root), "checkout", PHASE0_MANIFEST["author_commit"], "--"]
                   + list(PHASE0_MANIFEST["sha256"]), check=True)
    print("Phase 0 data: cloned", PHASE0_MANIFEST["author_commit"])
for relative, expected in PHASE0_MANIFEST["sha256"].items():
    src = source_root / relative
    if sha256(src) != expected:
        raise ValueError("Phase 0 checksum mismatch: " + relative)
    dst = Path(AUTHOR_ROOT) / relative
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
print("Đã thêm", len(PHASE0_MANIFEST["sha256"]), "file Hepth/MMConv vào", AUTHOR_ROOT)
"""

ANALYSIS = """# RE-Eval + bảng chi phí (CPU). Gói re_eval được nhúng nguyên văn từ repo.
import sys, shutil, importlib
RE_EVAL_SOURCES = __RE_EVAL__
pkg_root = WORK / "re_eval_pkg"
if pkg_root.exists():
    shutil.rmtree(pkg_root)
for name, text in RE_EVAL_SOURCES.items():
    (pkg_root / "re_eval").mkdir(parents=True, exist_ok=True)
    (pkg_root / "re_eval" / name).write_text(text, encoding="utf-8")
sys.path.insert(0, str(pkg_root))
for m in [m for m in sys.modules if m == "re_eval" or m.startswith("re_eval.")]:
    del sys.modules[m]
from re_eval import report as re_report

RE_OUT = WORK / "simpledyg_phase0_re_eval"
if RE_OUT.exists():
    shutil.rmtree(RE_OUT)
re_report.main(["--data-root", str(Path(AUTHOR_ROOT) / "resources"), "--datasets", *CFG["datasets"],
                "--runs", str(OUTPUT / "runs"), "--protocol", CFG["protocol"], "--out", str(RE_OUT)])

# Bảng chi phí: đo trên 1 seed, ngoại suy cho kế hoạch (5 seed × 3 biến thể).
per_seed = pd.read_csv(OUTPUT / "results_per_seed.csv")
cost = per_seed[["run_id", "dataset", "variant", "protocol", "seed", "best_epoch", "epochs_run",
                 "training_seconds", "testing_seconds", "peak_gpu_mb", "parameters", "ndcg5", "ndcg5_author", "jaccard"]].copy()
cost["sec_per_epoch"] = cost.training_seconds / cost.epochs_run.clip(lower=1)
cost["gpu_hours_per_run"] = (cost.training_seconds + cost.testing_seconds) / 3600
cost["gpu_hours_5seeds_x3variants"] = cost.gpu_hours_per_run * 15
cost.to_csv(RE_OUT / "phase0_cost.csv", index=False)
pd.set_option("display.width", 220)
display(cost.round(3))
display(pd.read_csv(RE_OUT / "summary_test.csv").round(4))
print((RE_OUT / "REPORT.md").read_text(encoding="utf-8")[:4000])
re_zip = shutil.make_archive(str(WORK / "simpledyg_phase0_re_eval"), "zip", RE_OUT)
from IPython.display import FileLink
display(FileLink(Path(re_zip).relative_to(WORK) if str(WORK) == "/kaggle/working" else re_zip))
"""

OUTRO = """## Đọc kết quả

* `phase0_cost.csv`: `sec_per_epoch`, `epochs_run`, `gpu_hours_per_run` → điền bảng ngân sách §6.5 của đề xuất.
* `summary_test.csv` / `REPORT.md`: SimpleDyG so với 8 heuristic không oracle; `ndcg5_rep_share`, `exp_recall5`, `collapse_mode_share`.
* **MMConv**: nếu `collapse_mode_share` ≥ 0.7 hoặc NDCG@5 ≈ tập hằng phổ biến (≈ .24 với top-5) thì hiện tượng sụp về node phổ biến của ML-10M lặp lại trên MMConv.
* **Hepth (không đặc trưng)**: mọi ego test là node mới (lịch sử rỗng), heuristic theo lịch sử = 0; mô hình chỉ có thể dựa vào độ phổ biến nếu không có `node_features.npy`.

Tải về `simpledyg_phase0_re_eval.zip` (và `simpledyg_<EXPERIMENT>.zip` nếu muốn giữ toàn bộ dự đoán) rồi đặt vào `results/phase0/`.
Hết phiên khi đang chạy: Add Output mới nhất, đặt `RESUME=True`, Run All (giống các vòng trước).
"""


def main(author_checkout: str):
    author = Path(author_checkout)
    base = json.loads((ROOT / "notebooks" / "SimpleDyG_Completion_2GPU.ipynb").read_text(encoding="utf-8"))
    src = lambda i: "".join(base["cells"][i]["source"])

    # runtime cell: swap embedded source for the patched one
    runtime_cell = src(5)
    tree = ast.parse(runtime_cell)
    literal = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "DUAL_RUNTIME_SOURCE":
            literal = ast.get_source_segment(runtime_cell, node.value)
            original = ast.literal_eval(node.value)
    assert literal and hashlib.sha256(original.encode()).hexdigest() == BASE_SHA
    patched = patch(original)
    new_sha = hashlib.sha256(patched.encode()).hexdigest()
    runtime_cell = runtime_cell.replace(literal, repr(patched)).replace(BASE_SHA, new_sha)
    assert runtime_cell.count(new_sha) == 2

    configure = src(9).replace('OUTPUT = WORK / "simpledyg_2gpu_results"', 'OUTPUT = WORK / f"simpledyg_{EXPERIMENT}"')
    if 'OUTPUT = WORK / f"simpledyg_{EXPERIMENT}"' not in configure:
        raise AssertionError("configure cell changed")
    conclusion = src(13)

    manifest = dict(author_commit=AUTHOR_COMMIT, sha256={f: sha(author / f) for f in DATA_FILES})
    re_eval_sources = {p.name: p.read_text(encoding="utf-8") for p in sorted((ROOT / "re_eval").glob("*.py"))}

    cells = [
        cell("markdown", INTRO), cell("code", SETTINGS),
        cell("markdown", src(2)), cell("code", src(3)),
        cell("markdown", src(4) + "\n\nRuntime = runtime 100 run (SHA `e6e61428…`) + bản vá `tools/phase0_runtime_patch.py` (thêm Hepth/MMConv, offset split theo dataset). SHA mới: `" + new_sha + "`."),
        cell("code", runtime_cell),
        cell("markdown", src(6)), cell("code", src(7)),
        cell("markdown", "### 3b. Dữ liệu Hepth và MMConv"), cell("code", DATA_CELL.replace("__MANIFEST__", json.dumps(manifest, indent=1))),
        cell("markdown", src(8)), cell("code", configure),
        cell("markdown", src(10)), cell("code", src(11)),
        cell("markdown", src(12)), cell("code", conclusion),
        cell("markdown", "## 7. RE-Eval và chi phí (CPU)"), cell("code", ANALYSIS.replace("__RE_EVAL__", repr(re_eval_sources))),
        cell("markdown", OUTRO),
    ]
    for c in cells:
        if c["cell_type"] == "code":
            ast.parse(c["source"])
    nb = dict(cells=cells, metadata=base["metadata"], nbformat=4, nbformat_minor=5)
    out_nb = ROOT / "notebooks" / "SimpleDyG_Phase0_2GPU.ipynb"
    out_nb.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

    out_zip = ROOT / "notebooks" / "SimpleDyG_Phase0_Data.zip"
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in DATA_FILES:
            z.write(author / f, f)
        z.writestr("PHASE0_DATA_MANIFEST.json", json.dumps(manifest, indent=1))
    print("wrote", out_nb, out_nb.stat().st_size, "bytes;", out_zip, out_zip.stat().st_size, "bytes; runtime", new_sha)


if __name__ == "__main__":
    main(sys.argv[1])
