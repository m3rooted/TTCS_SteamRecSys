"""Lệnh tải dữ liệu, gợi ý game và chạy thực nghiệm."""

import argparse
import csv
import hashlib
import shutil
import sys
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data/raw/games.csv"
REPORT_PATH = ROOT / "reports/metadata_experiment.csv"
DATA_URL = (
    "https://huggingface.co/datasets/FronkonGames/steam-games-dataset/resolve/"
    "52ba62abfa707a2fa31f4d147c2777a9d9fbd2da/games.csv?download=true"
)
DATA_SHA256 = "1b48008b01a799d82385d6e66ba0cb65dd477b6aa4b6c2ec8c443025ab6880ad"


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download_data(path):
    if path.exists():
        if not path.is_file() or sha256(path) != DATA_SHA256:
            raise ValueError(
                f"{path} không khớp snapshot FronkonGames. "
                "Dùng download-data --data với một đường dẫn mới nếu cần tải bản gốc."
            )
        print(f"Đã có snapshot đúng SHA-256 tại {path}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    print("Đang tải catalog Steam (khoảng 400 MB)...", flush=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.part")
    try:
        with urlopen(DATA_URL, timeout=120) as response, temporary.open("xb") as file:
            shutil.copyfileobj(response, file, length=1024 * 1024)
        if sha256(temporary) != DATA_SHA256:
            raise ValueError("Mã SHA-256 của CSV tải về không khớp.")
        if path.exists():
            raise FileExistsError(f"Đường dẫn đích đã được tạo trong lúc tải: {path}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"Đã tải {path}")


def main():
    parser = argparse.ArgumentParser(description="Gợi ý game từ catalog Steam")
    parser.add_argument("command", choices=("download-data", "recommend", "experiment"))
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--game", help="Tên hoặc AppID của game mẫu")
    parser.add_argument(
        "--model", choices=("popularity", "basic", "content", "advanced"), default="advanced",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Đường dẫn CSV kết quả thực nghiệm")
    args = parser.parse_args()

    if args.command == "recommend" and not args.game:
        parser.error("recommend cần --game.")
    if args.top_k < 1:
        parser.error("--top-k phải lớn hơn 0.")
    if args.command == "experiment" and (args.queries < 1 or args.seed < 0):
        parser.error("--queries phải lớn hơn 0 và --seed phải không âm.")
    if args.command == "experiment" and args.output and args.output.resolve() == args.data.resolve():
        parser.error("--output phải khác tệp CSV đầu vào.")

    try:
        if args.command == "download-data":
            download_data(args.data)
            return

        if not args.data.is_file():
            hint = ""
            if args.data.resolve() == DATA_PATH:
                hint = " Dùng 'python main.py download-data' để tải dữ liệu."
            parser.error(f"Không tìm thấy tệp CSV: {args.data}.{hint}")

        from recommender import Recommender, load_games

        games = load_games(args.data)
        if args.command == "recommend":
            result = Recommender(games).recommend(args.game, args.model, args.top_k)
        else:
            from experiment import run_experiment

            result = run_experiment(games, args.top_k, args.queries, args.seed)
            output = args.output
            if args.data.resolve() == DATA_PATH and (args.top_k, args.queries, args.seed) == (10, 500, 42):
                output = output or REPORT_PATH
            if output is not None:
                output.parent.mkdir(parents=True, exist_ok=True)
                result.assign(data_sha256=sha256(args.data)).to_csv(output, index=False)
                print(f"Đã lưu kết quả tại {output}")
        print(result.to_string(index=False, na_rep="-", float_format="{:.4f}".format))
    except ModuleNotFoundError:
        parser.error("Thiếu thư viện. Chạy 'python -m pip install -r requirements.txt'.")
    except (csv.Error, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
