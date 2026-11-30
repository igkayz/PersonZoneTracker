# -*- coding: utf-8 -*-
"""
Универсальная утилита добавления видео-датасетов (v7):
Поддерживает:
  - YouTube (youtube.com, youtu.be, Shorts) через yt-dlp
  - ВКонтакте / VK Видео (vk.com, vkvideo.ru) через yt-dlp
  - Яндекс Диск (disk.yandex.ru, disk.yandex.com, yadi.sk) через официальный публичный API
  - RuTube, Vimeo и другие хостинги через yt-dlp
  - GitHub (автоконвертация blob -> raw.githubusercontent.com) и любые прямые URL .mp4
  - Локальные файлы .mp4 / .webm / .mov / .avi с компьютера

Запуск из терминала:
    python add_dataset.py
    python add_dataset.py --source "https://vk.com/video-..." --name "Камера ВК" --split train
    python add_dataset.py --source "https://disk.yandex.ru/i/..." --name "Подстанция ЯДиск" --split train
    python add_dataset.py --list
"""

import os
import re
import sys
import json
import shutil
import hashlib
import sqlite3
import argparse
import urllib.request
from urllib.parse import urlparse, unquote, quote

DB_PATH = "nvidia_person_datasets_80_20.db"
RAW_VIDEOS_DIR = os.path.join("datasets", "raw_videos")


def get_db_conn(db_path=DB_PATH):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=MEMORY;")
    except sqlite3.OperationalError:
        pass
    return conn


def is_youtube_url(url: str) -> bool:
    u = (url or "").lower().strip()
    return ("youtube.com/" in u) or ("youtu.be/" in u)


def is_vk_url(url: str) -> bool:
    u = (url or "").lower().strip()
    return ("vk.com/" in u) or ("vkvideo.ru/" in u)


def is_yandex_disk_url(url: str) -> bool:
    u = (url or "").lower().strip()
    return ("disk.yandex." in u) or ("yadi.sk/" in u)


def is_ytdlp_platform_url(url: str) -> bool:
    """Проверяет, относится ли ссылка к видеохостингу (YouTube, VK, RuTube, Vimeo, OK и т.д.)."""
    u = (url or "").lower().strip()
    if is_youtube_url(u) or is_vk_url(u):
        return True
    return any(dom in u for dom in ("rutube.ru/", "vimeo.com/", "ok.ru/", "dailymotion.com/", "twitch.tv/"))


def normalize_video_url(url: str) -> str:
    """Преобразует ссылки GitHub (blob/raw) в прямые raw.githubusercontent.com и очищает пробелы."""
    url = (url or "").strip()
    if not url or url.startswith("local://"):
        return url

    m = re.match(r"^https?://github\.com/([^/]+)/([^/]+)/(?:blob|raw)/(.+)$", url, re.IGNORECASE)
    if m:
        owner, repo, rest = m.group(1), m.group(2), m.group(3)
        rest = re.sub(r"\?raw=true$", "", rest, flags=re.IGNORECASE)
        return f"https://raw.githubusercontent.com/{owner}/{repo}/{rest}"

    return url


def sanitize_filename(raw_name: str, fallback="custom_video.mp4") -> str:
    """Формирует безопасное имя видеофайла на латинице с расширением .mp4/.webm."""
    base = unquote(os.path.basename((raw_name or "").split("?")[0])).strip()
    if not base:
        base = fallback
    stem, ext = os.path.splitext(base)
    ext = ext.lower() if ext.lower() in (".mp4", ".webm", ".mov", ".avi", ".mkv") else ".mp4"
    clean_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-")
    if not clean_stem:
        clean_stem = "custom_video"
    return f"{clean_stem}{ext}"


def make_unique_video_name(db_path: str, desired_name: str) -> str:
    """Гарантирует уникальность video_name в SQLite и в папке datasets/raw_videos/."""
    clean = sanitize_filename(desired_name)
    stem, ext = os.path.splitext(clean)

    existing = set()
    if os.path.exists(db_path):
        try:
            conn = get_db_conn(db_path)
            cur = conn.cursor()
            cur.execute("SELECT video_name FROM video_datasets")
            existing = {r[0].lower() for r in cur.fetchall()}
            conn.close()
        except Exception:
            pass

    candidate = clean
    idx = 2
    while candidate.lower() in existing:
        candidate = f"{stem}_{idx}{ext}"
        idx += 1
    return candidate


def probe_video_metadata(local_path: str):
    """Автоматически определяет разрешение, FPS и число кадров через OpenCV."""
    resolution = "1280x720"
    fps = 30
    total_frames = 300
    try:
        import cv2
        cap = cv2.VideoCapture(local_path)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            f = cap.get(cv2.CAP_PROP_FPS) or 0
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if w > 0 and h > 0:
                resolution = f"{w}x{h}"
            if 1 <= f <= 240:
                fps = int(round(f))
            if n > 0:
                total_frames = n
            cap.release()
    except Exception:
        pass
    return resolution, fps, total_frames


def _download_http_stream(direct_url: str, dest_path: str, progress_cb=None):
    """Скачивает файл по прямому HTTP/HTTPS URL во временный .part и переносит в dest_path."""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".part"
    req = urllib.request.Request(direct_url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "*/*"
    })
    try:
        with urllib.request.urlopen(req, timeout=90) as resp, open(tmp_path, "wb") as out_f:
            total_bytes = int(resp.headers.get("Content-Length", 0) or 0)
            downloaded = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if progress_cb:
                    progress_cb(downloaded, total_bytes)
        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) < 1024:
            raise RuntimeError("Скачанный файл пустой или поврежден (меньше 1 КБ).")
        shutil.move(tmp_path, dest_path)
        return os.path.getsize(dest_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def download_yandex_disk_video(public_url: str, dest_path: str, progress_cb=None):
    """Получает прямую ссылку через публичный API Яндекс Диска и скачивает видеофайл."""
    api_url = f"https://cloud-api.yandex.net/v1/disk/public/resources/download?public_key={quote(public_url, safe='')}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        raise RuntimeError(
            f"Не удалось получить ссылку от Яндекс Диска ({e}). "
            f"Убедитесь, что доступ к файлу открыт «По ссылке» и это одиночный видеофайл."
        )

    href = data.get("href")
    if not href:
        raise RuntimeError(f"Яндекс Диск не вернул ссылку для скачивания: {data}")

    return _download_http_stream(href, dest_path, progress_cb=progress_cb)


def download_via_ytdlp(url: str, dest_path: str, progress_cb=None):
    """
    Универсальный загрузчик через yt-dlp для YouTube, VK (vk.com / vkvideo.ru), RuTube и др.
    Использует устойчивый каскад форматов (включая видеопоток без звука — для OpenCV/YOLO звук не нужен).
    """
    try:
        import yt_dlp
    except ImportError:
        raise RuntimeError("Для скачивания с YouTube/VK установите библиотеку: pip install -U yt-dlp")

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_base = os.path.splitext(dest_path)[0] + "_yt_tmp"

    def _hook(d):
        if progress_cb and d.get("status") == "downloading":
            done = int(d.get("downloaded_bytes") or 0)
            total = int(d.get("total_bytes") or d.get("total_bytes_estimate") or 0)
            progress_cb(done, total)

    if is_youtube_url(url):
        attempts = [
            {
                "format": "best[ext=mp4][height<=720]/bestvideo[ext=mp4][height<=720]/best[ext=mp4]/bestvideo[ext=mp4]/bestvideo/best",
                "extractor_args": {"youtube": {"player_client": ["android_vr", "android", "web"]}},
            },
            {
                "format": "bestvideo[height<=720]/best[height<=720]/bestvideo/best",
                "extractor_args": {"youtube": {"player_client": ["tv_embedded", "ios", "mweb"]}},
            },
            {
                "format": "18/22/136/135/134/best",
            },
            {},
        ]
    else:
        # Для VK (vk.com / vkvideo.ru), RuTube и других платформ
        attempts = [
            {"format": "best[ext=mp4][height<=720]/bestvideo[ext=mp4][height<=720]/best[ext=mp4]/best"},
            {"format": "bestvideo[height<=720]/best[height<=720]/bestvideo/best"},
            {},
        ]

    last_err = None
    parent = os.path.dirname(dest_path)
    prefix = os.path.basename(tmp_base)

    for extra_opts in attempts:
        for fn in os.listdir(parent):
            if fn.startswith(prefix):
                try:
                    os.remove(os.path.join(parent, fn))
                except OSError:
                    pass

        ydl_opts = {
            "outtmpl": tmp_base + ".%(ext)s",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "retries": 2,
            "progress_hooks": [_hook],
        }
        ydl_opts.update(extra_opts)

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                downloaded_file = ydl.prepare_filename(info)

            if not os.path.exists(downloaded_file):
                for fn in os.listdir(parent):
                    if fn.startswith(prefix) and not fn.endswith(".part"):
                        downloaded_file = os.path.join(parent, fn)
                        break

            if os.path.exists(downloaded_file) and os.path.getsize(downloaded_file) >= 1024:
                shutil.move(downloaded_file, dest_path)
                return os.path.getsize(dest_path)
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(
        f"Не удалось скачать видео с площадки ({last_err}). "
        f"Обновите загрузчик: pip install -U yt-dlp"
    )


def download_video_file(url: str, dest_path: str, progress_cb=None):
    """Единая точка скачивания: Яндекс Диск, YouTube, VK, RuTube, GitHub или прямой HTTP URL."""
    url = normalize_video_url(url)
    if is_yandex_disk_url(url):
        return download_yandex_disk_video(url, dest_path, progress_cb=progress_cb)
    if is_ytdlp_platform_url(url):
        return download_via_ytdlp(url, dest_path, progress_cb=progress_cb)
    return _download_http_stream(url, dest_path, progress_cb=progress_cb)


def _insert_video_record(
    db_path: str,
    video_name: str,
    source_provider: str,
    split_group: str,
    direct_url: str,
    local_video_path: str,
    resolution: str,
    fps: int,
    total_frames: int,
    scene_description: str,
    is_downloaded: int,
):
    split_group = "val" if str(split_group).lower().strip() == "val" else "train"
    split_ratio = 20 if split_group == "val" else 80

    conn = get_db_conn(db_path)
    cur = conn.cursor()
    cur.execute("SELECT id, video_name FROM video_datasets WHERE direct_url = ?", (direct_url,))
    dup = cur.fetchone()
    if dup:
        conn.close()
        raise ValueError(f"Видео с этой ссылкой уже добавлено в БД под ID #{dup['id']} ({dup['video_name']}).")

    cur.execute("""
        INSERT INTO video_datasets (
            video_name, source_provider, split_group, split_ratio_pct,
            direct_url, local_video_path, resolution, fps, total_frames,
            annotated_person_boxes, default_polygon, factory_polygon,
            has_custom_line, scene_description, is_downloaded
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', '[]', 0, ?, ?)
    """, (
        video_name, source_provider, split_group, split_ratio,
        direct_url, local_video_path.replace("\\", "/"), resolution,
        int(fps), int(total_frames), max(100, int(total_frames)),
        scene_description, int(is_downloaded)
    ))
    new_id = cur.lastrowid
    conn.commit()
    cur.execute("SELECT * FROM video_datasets WHERE id = ?", (new_id,))
    row = dict(cur.fetchone())
    conn.close()
    return row


def _derive_filename_from_url(norm_url: str) -> str:
    if is_youtube_url(norm_url):
        m_v = re.search(r"(?:v=|shorts/|youtu\.be/)([A-Za-z0-9_-]{6,15})", norm_url)
        yt_id = m_v.group(1) if m_v else hashlib.md5(norm_url.encode()).hexdigest()[:8]
        return f"yt_{yt_id}.mp4"
    if is_vk_url(norm_url):
        m_vk = re.search(r"(?:video|clip)(-?\d+_\d+)", norm_url)
        vk_id = m_vk.group(1) if m_vk else hashlib.md5(norm_url.encode()).hexdigest()[:8]
        return f"vk_{vk_id}.mp4"
    if is_yandex_disk_url(norm_url):
        tail = norm_url.rstrip("/").split("/")[-1]
        clean_tail = re.sub(r"[^a-zA-Z0-9_-]+", "", tail)[:12] or hashlib.md5(norm_url.encode()).hexdigest()[:8]
        return f"yadisk_{clean_tail}.mp4"
    parsed = urlparse(norm_url)
    return os.path.basename(parsed.path) or "custom_video.mp4"


def _detect_provider_label(norm_url: str) -> str:
    if is_youtube_url(norm_url):
        return "YouTube (yt-dlp)"
    if is_vk_url(norm_url):
        return "VK Видео (yt-dlp)"
    if is_yandex_disk_url(norm_url):
        return "Яндекс Диск (API)"
    parsed = urlparse(norm_url)
    return f"Web ({parsed.netloc or 'URL'})"


def register_dataset_from_url(
    url: str,
    title: str = "",
    split_group: str = "train",
    db_path: str = DB_PATH,
    download_now: bool = True,
    progress_cb=None,
):
    """Добавляет видео по ссылке (YouTube / VK / Яндекс Диск / GitHub / URL) в SQLite и скачивает в datasets/raw_videos/."""
    norm_url = normalize_video_url(url)
    if not norm_url.startswith(("http://", "https://")):
        raise ValueError("Ссылка должна начинаться с http:// или https://")

    raw_fname = _derive_filename_from_url(norm_url)
    video_name = make_unique_video_name(db_path, raw_fname)
    local_rel = os.path.join("datasets", "raw_videos", video_name).replace("\\", "/")

    is_downloaded = 0
    resolution, fps, total_frames = "1280x720", 30, 300

    if download_now:
        download_video_file(norm_url, local_rel, progress_cb=progress_cb)
        is_downloaded = 1
        resolution, fps, total_frames = probe_video_metadata(local_rel)

    provider = _detect_provider_label(norm_url)
    desc = (title or "").strip() or f"{provider}: {video_name} ({resolution}, {fps} FPS)"

    return _insert_video_record(
        db_path=db_path,
        video_name=video_name,
        source_provider=provider,
        split_group=split_group,
        direct_url=norm_url,
        local_video_path=local_rel,
        resolution=resolution,
        fps=fps,
        total_frames=total_frames,
        scene_description=desc,
        is_downloaded=is_downloaded,
    )


def register_dataset_from_local_file(
    src_path: str = None,
    file_bytes: bytes = None,
    filename: str = "custom_video.mp4",
    title: str = "",
    split_group: str = "train",
    db_path: str = DB_PATH,
):
    """Копирует локальный .mp4 файл (или байты из браузера) в datasets/raw_videos/ и добавляет в SQLite."""
    if src_path is not None:
        if not os.path.isfile(src_path):
            raise FileNotFoundError(f"Файл не найден: {src_path}")
        filename = os.path.basename(src_path)

    video_name = make_unique_video_name(db_path, filename)
    os.makedirs(RAW_VIDEOS_DIR, exist_ok=True)
    local_rel = os.path.join("datasets", "raw_videos", video_name).replace("\\", "/")

    if src_path is not None:
        if os.path.abspath(src_path) != os.path.abspath(local_rel):
            shutil.copy2(src_path, local_rel)
    elif file_bytes is not None:
        if len(file_bytes) < 1024:
            raise ValueError("Файл слишком маленький или пустой.")
        with open(local_rel, "wb") as f:
            f.write(file_bytes)
    else:
        raise ValueError("Нужно передать путь к файлу или его содержимое.")

    resolution, fps, total_frames = probe_video_metadata(local_rel)
    desc = (title or "").strip() or f"Локальное видео ({video_name}, {resolution}, {fps} FPS)"

    return _insert_video_record(
        db_path=db_path,
        video_name=video_name,
        source_provider="Local File",
        split_group=split_group,
        direct_url=f"local://{video_name}",
        local_video_path=local_rel,
        resolution=resolution,
        fps=fps,
        total_frames=total_frames,
        scene_description=desc,
        is_downloaded=1,
    )


def delete_dataset(video_id: int, db_path: str = DB_PATH, remove_file: bool = False):
    """Удаляет запись датасета из SQLite ТОЛЬКО по явному запросу пользователя."""
    conn = get_db_conn(db_path)
    cur = conn.cursor()
    cur.execute("SELECT id, video_name, local_video_path FROM video_datasets WHERE id = ?", (int(video_id),))
    row = cur.fetchone()
    if not row:
        conn.close()
        return False, "Видео с таким ID не найдено."

    cur.execute("DELETE FROM video_datasets WHERE id = ?", (int(video_id),))
    conn.commit()
    conn.close()

    if remove_file and row["local_video_path"] and os.path.isfile(row["local_video_path"]):
        try:
            os.remove(row["local_video_path"])
        except OSError:
            pass
    return True, f"Видео #{video_id} ({row['video_name']}) удалено из базы данных."


def list_datasets(db_path: str = DB_PATH):
    if not os.path.exists(db_path):
        print(f"[ИНФО] База данных {db_path} еще не создана. Сначала запустите app_server.py.")
        return
    conn = get_db_conn(db_path)
    cur = conn.cursor()
    cur.execute("SELECT id, split_group, video_name, resolution, fps, is_downloaded, scene_description FROM video_datasets ORDER BY id ASC")
    rows = cur.fetchall()
    conn.close()
    print(f"\nВсего видео в {db_path}: {len(rows)}")
    print("-" * 95)
    for r in rows:
        st = "НА ДИСКЕ" if r["is_downloaded"] else "ПО ССЫЛКЕ"
        print(f"#{r['id']:<3} [{r['split_group'].upper():<5}] {r['video_name']:<34} {r['resolution']:<10} {r['fps']:>2}fps | {st:<9} | {r['scene_description']}")
    print("-" * 95)


def interactive_cli(db_path=DB_PATH):
    print("=" * 78)
    print(" ДОБАВЛЕНИЕ СВОЕГО ВИДЕО-ДАТАСЕТА В SQLite (YOLO Person Zone Tracker v7)")
    print("=" * 78)
    print("Поддерживаются:")
    print("  1) Ссылки на VK Видео (vk.com / vkvideo.ru), Яндекс Диск (disk.yandex.ru / yadi.sk)")
    print("  2) Ссылки на YouTube, RuTube, GitHub (blob/raw) или прямые URL .mp4")
    print("  3) Путь к локальному файлу .mp4 на компьютере (можно перетащить файл в окно)")
    print("-" * 78)

    src = input("Вставьте ссылку на видео или путь к .mp4 файлу: ").strip().strip('"').strip("'")
    if not src:
        print("Отменено: пустой ввод.")
        return

    title = input("Название / описание камеры (Enter — заполнить автоматически): ").strip()
    split = input("Выборка для обучения [train / val] (Enter = train): ").strip().lower() or "train"
    if split not in ("train", "val"):
        split = "train"

    try:
        if src.startswith(("http://", "https://")):
            print(f"\n[1/2] Скачивание видео: {normalize_video_url(src)}")
            def _prog(done, total):
                mb = done / (1024 * 1024)
                if total > 0:
                    pct = int(done * 100 / total)
                    print(f"\r      Загружено: {mb:.1f} МБ ({pct}%)", end="", flush=True)
                else:
                    print(f"\r      Загружено: {mb:.1f} МБ", end="", flush=True)
            row = register_dataset_from_url(src, title=title, split_group=split, db_path=db_path, download_now=True, progress_cb=_prog)
            print()
        else:
            print(f"\n[1/2] Копирование локального файла в datasets/raw_videos/...")
            row = register_dataset_from_local_file(src_path=src, title=title, split_group=split, db_path=db_path)

        print(f"[2/2] ГОТОВО! Датасет добавлен в SQLite:")
        print(f"      ID         : #{row['id']}")
        print(f"      Источник   : {row['source_provider']}")
        print(f"      Файл       : {row['local_video_path']}")
        print(f"      Параметры  : {row['resolution']} @ {row['fps']} FPS ({row['total_frames']} кадров)")
        print(f"      Выборка    : {row['split_group'].upper()} ({row['split_ratio_pct']}%)")
        print(f"      Зона       : не задана (нарисуйте в веб-интерфейсе)")
        print("\nТеперь просто обновите страницу в браузере (или запустите start.bat)!")
    except Exception as e:
        print(f"\n[ОШИБКА] Не удалось добавить датасет: {e}")


def main():
    parser = argparse.ArgumentParser(description="Утилита добавления видео-датасетов в SQLite (v7)")
    parser.add_argument("--source", type=str, help="URL видео (VK/Яндекс Диск/YouTube/GitHub/.mp4) или путь к файлу")
    parser.add_argument("--name", type=str, default="", help="Название / описание видео")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val"], help="Группа выборки (train/val)")
    parser.add_argument("--no-download", action="store_true", help="Не скачивать URL сразу, только добавить запись в БД")
    parser.add_argument("--list", action="store_true", help="Показать все датасеты в БД")
    parser.add_argument("--delete", type=int, help="Удалить датасет по ID")
    parser.add_argument("--db", type=str, default=DB_PATH, help="Путь к файлу SQLite БД")
    args = parser.parse_args()

    if args.list:
        list_datasets(args.db)
        return
    if args.delete is not None:
        ok, msg = delete_dataset(args.delete, db_path=args.db)
        print(msg)
        return
    if args.source:
        src = args.source.strip().strip('"').strip("'")
        if src.startswith(("http://", "https://")):
            row = register_dataset_from_url(src, title=args.name, split_group=args.split, db_path=args.db, download_now=not args.no_download)
        else:
            row = register_dataset_from_local_file(src_path=src, title=args.name, split_group=args.split, db_path=args.db)
        print(f"[OK] Добавлено видео #{row['id']}: {row['video_name']} ({row['resolution']}, {row['fps']} FPS)")
        return

    interactive_cli(args.db)


if __name__ == "__main__":
    main()
