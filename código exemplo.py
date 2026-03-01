# @title
!pip install earthaccess pandas openpyxl

# =========================
# PIPELINE FINAL COMPLETO (CORRIGIDO)
# - Busca granule (earthaccess)
# - Download isolado por amostra (evita misturar requisições)
# - Ignora DataPlane / Browse / Preview / Renderizações (não entram como banda)
#   => só aceita GeoTIFF single-band com padrão _Bxx (ou _B3N) no nome
# - Recorte em METROS (200m x 200m) centrado no ponto
# - Reamostragem para resolução alvo (10m) => chip 20x20
# - Normalização 0..1 (percentis 2–98) por banda e por chip
# - Salva em raw/<classe>/<id>/ (chip_raw.npy, chip_norm.npy, meta.json)
# =========================

import re
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import rasterio
import pandas as pd
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from pyproj import CRS, Transformer

import earthaccess

auth = earthaccess.login() #Amigda124578!

db_ = pd.read_excel('/content/Banco de Dados Positivo-Negativo (1).xlsx')

sample_size=50
db = pd.concat([db_[db_['classe_balanceamento']=='NEGATIVO'].sample(sample_size),
                db_[db_['classe_balanceamento']=='POSITIVO'].sample(sample_size)])

# -------------------------
# CONFIG
# -------------------------
DELTA_DEG = 0.002

# CHIP_SIZE_M define o tamanho físico do chip (em metros) e a conversão “graus -> metros” é feita via uma projeção
# local em metros (AEQD – Azimuthal Equidistant) centrada no próprio ponto (lat, lon). O fluxo é: (1) convertemos
# o centro (lon, lat) de EPSG:4326 para o CRS local AEQD, onde a unidade é metro; (2) criamos um quadrado de
# +/- CHIP_SIZE_M/2 em X e Y nesse CRS local; (3) transformamos os quatro limites desse quadrado do CRS local para
# o CRS nativo do raster (que pode ser UTM, sinusoidal, etc.); (4) com esses bounds no CRS do raster, usamos
# rasterio.windows.from_bounds(...) para construir a janela de leitura. Isso torna o recorte independente da resolução
# do arquivo: qualquer banda/produto, mesmo com CRS e pixel size diferentes, é recortada pela mesma área no solo.

# A adaptação a diferentes imagens vem exatamente desse “buffer em metros” + transformação de CRS: não assumimos que
# o raster está em metros, nem que todas as bandas tenham o mesmo CRS/resolução. Para cada GeoTIFF, calculamos a
# Window no CRS específico daquele arquivo e lemos a janela de forma boundless (com fill_value), garantindo consistência
# mesmo quando o chip cai parcialmente fora do tile. Em seguida, a padronização final do shape é feita pela reamostragem
# definida em TARGET_RES_M (out_shape), o que permite que VNIR/SWIR (ou outros produtos) terminem sempre no mesmo HxW,
# prontos para empilhamento e treino em lote.

CHIP_SIZE_M = 200     # 200m x 200m
TARGET_RES_M = 10     # 10m/pixel => 20x20
FILL_VALUE = 0

PRODUCT_SHORT = "AST_07"
PRODUCT_VERSION = "004"
TEMPORAL = ("2000-01-01", "2007-12-31")
COUNT = 1
DAY_NIGHT_FLAG = "day"
CLOUD_COVER = (0, 20)

RAW_ROOT = Path("/content/raw")
DOWNLOAD_ROOT = Path("/content/earthaccess_downloads")

# Opcional: defina uma ordem canônica por produto.
# Se não souber, deixe vazio e será ordenação numérica estável do token.
# Exemplo:
# CANONICAL_ORDER_BY_PRODUCT = {
#     "AST_07.004": ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09"]
# }
CANONICAL_ORDER_BY_PRODUCT = {}

# -------------------------
# FILTRO: EXCLUI DataPlane / Browse / Preview / Renderizações
# -------------------------
EXCLUDE_TIF_SUBSTRINGS = (
    "dataplane",
    "browse",
    "preview",
    "render",
    "rgb",
    "truecolor",
    "falsecolor",
    "quicklook",
    "thumbnail",
    "mosaic",
)

BAND_REGEX = re.compile(r"_B([0-9]{1,2}N?)\b", flags=re.IGNORECASE)

def is_valid_band_tif(tif: Path) -> bool:
    """
    Só aceita:
    - nome NÃO contém termos típicos de browse/render/dataplane
    - nome contém padrão _Bxx (ou _B3N)
    - GeoTIFF com exatamente 1 banda (src.count == 1)
    """
    name = tif.name.lower()

    # 1) Exclui browse/render/dataplane
    if any(s in name for s in EXCLUDE_TIF_SUBSTRINGS):
        return False

    # 2) Só aceita arquivos com padrão de banda no nome
    if not BAND_REGEX.search(tif.name):
        return False

    # 3) Garante que é single-band (render/browse costuma ser 3 bandas)
    try:
        with rasterio.open(tif) as src:
            if src.count != 1:
                return False
    except Exception:
        return False

    return True


def band_token_from_filename(p: Path) -> str:
    """
    Extrai token estável de banda: 'B01', 'B3N', etc.
    """
    m = BAND_REGEX.search(p.name)
    if not m:
        raise ValueError(f"Arquivo não parece banda (_Bxx): {p.name}")
    return "B" + m.group(1).upper()


def sort_tokens(product_key: str, tokens: list[str]) -> list[str]:
    """
    Ordena tokens de forma estável:
    - Se houver ordem canônica definida, usa como prioridade.
    - Caso contrário, ordena numericamente (B01, B02, ..., B3N depois do B3).
    """
    canonical = CANONICAL_ORDER_BY_PRODUCT.get(product_key)

    def numericish_key(t: str):
        m = re.match(r"^B([0-9]{1,2})(N?)$", t)
        if m:
            return (0, int(m.group(1)), 1 if m.group(2) else 0)
        return (1, t)

    if canonical:
        rank = {t: i for i, t in enumerate(canonical)}
        return sorted(tokens, key=lambda t: (rank.get(t, 10_000), numericish_key(t)))

    return sorted(tokens, key=numericish_key)


# -------------------------
# METERS -> RASTER WINDOW (robusto)
# -------------------------
def local_aeqd_crs(lat: float, lon: float) -> CRS:
    """
    Projeção local em metros centrada no ponto (azimuthal equidistant).
    """
    return CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs"
    )


def make_chip_window_meters(src: rasterio.io.DatasetReader, lat: float, lon: float, chip_size_m: float):
    """
    Constrói uma Window no CRS do raster correspondente a um quadrado chip_size_m x chip_size_m em metros,
    centrado em (lat, lon).
    """
    half = chip_size_m / 2.0

    crs_wgs = CRS.from_epsg(4326)
    crs_local = local_aeqd_crs(lat, lon)
    crs_raster = src.crs

    to_local = Transformer.from_crs(crs_wgs, crs_local, always_xy=True)
    local_to_raster = Transformer.from_crs(crs_local, crs_raster, always_xy=True)

    # Centro em metros (CRS local)
    cx, cy = to_local.transform(lon, lat)

    # Bounds do quadrado em CRS local (metros)
    left_l, right_l = cx - half, cx + half
    bottom_l, top_l = cy - half, cy + half

    # Converte bounds para CRS do raster
    left_r, bottom_r = local_to_raster.transform(left_l, bottom_l)
    right_r, top_r = local_to_raster.transform(right_l, top_l)

    xmin, xmax = min(left_r, right_r), max(left_r, right_r)
    ymin, ymax = min(bottom_r, top_r), max(bottom_r, top_r)

    return from_bounds(xmin, ymin, xmax, ymax, transform=src.transform)


# -------------------------
# READ + RESAMPLE + NORMALIZE
# -------------------------
def read_resampled_chip(tif: Path, lat: float, lon: float, chip_size_m: float, target_res_m: float) -> np.ndarray:
    """
    Lê chip por metros e reamostra para shape fixo chip_size_m/target_res_m.
    200/10 => 20x20.
    """
    out_size = int(chip_size_m / target_res_m)
    if out_size <= 0:
        raise ValueError("chip_size_m/target_res_m deve ser >= 1")

    with rasterio.open(tif) as src:
        win = make_chip_window_meters(src, lat, lon, chip_size_m)

        data = src.read(
            1,
            window=win,
            out_shape=(out_size, out_size),
            resampling=Resampling.bilinear,  # contínuo
            boundless=True,
            fill_value=FILL_VALUE,
        )

    return data


def normalize_01(arr: np.ndarray) -> np.ndarray:
    """
    Normaliza para [0,1] usando percentis 2–98 (estável para chip 20x20).
    """
    a = arr.astype(np.float32)
    lo, hi = np.nanpercentile(a, 2), np.nanpercentile(a, 98)

    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(a, dtype=np.float32)

    a = np.clip(a, lo, hi)
    return (a - lo) / (hi - lo)


# -------------------------
# DOWNLOAD ISOLADO POR AMOSTRA
# -------------------------
def download_granules_to(granules, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Versões recentes aceitam local_path. Fallback move arquivos.
    try:
        earthaccess.download(granules, local_path=str(out_dir))
        return
    except TypeError:
        paths = earthaccess.download(granules)
        for p in paths:
            p = Path(p)
            if p.exists():
                tgt = out_dir / p.name
                p.replace(tgt)


def collect_band_tifs(download_dir: Path, debug: bool = False) -> dict[str, Path]:
    """
    Retorna token -> tif APENAS de bandas reais.
    Exclui DataPlane/browse/render e qualquer tif multibanda.
    """
    out = {}
    for tif in download_dir.rglob("*.tif"):
        if not is_valid_band_tif(tif):
            if debug:
                print(f"[SKIP] {tif.name}")
            continue
        token = band_token_from_filename(tif)
        out.setdefault(token, tif)  # mantém o primeiro em caso de duplicata
        if debug:
            print(f"[KEEP] {tif.name} -> {token}")
    return out

# -------------------------
# LOOP PRINCIPAL
# db deve existir e conter:
# - numero_amostra
# - latitude_wgs84_decimal
# - longitude_wgs84_decimal
# - classe_balanceamento
# -------------------------
product_key = f"{PRODUCT_SHORT}.{PRODUCT_VERSION}"

for sample_id, lat, lon, classe in db[
    ["numero_amostra", "latitude_wgs84_decimal", "longitude_wgs84_decimal", "classe_balanceamento"]
].itertuples(index=False, name=None):

    print(sample_id)

    # Pasta única por amostra para evitar misturar requisições
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    sample_download_dir = DOWNLOAD_ROOT / f"{run_tag}_id-{sample_id}"

    search_kwargs = dict(
        short_name=PRODUCT_SHORT,
        version=PRODUCT_VERSION,
        bounding_box=(lon - DELTA_DEG, lat - DELTA_DEG, lon + DELTA_DEG, lat + DELTA_DEG),
        temporal=TEMPORAL,
        count=COUNT,
        day_night_flag=DAY_NIGHT_FLAG,
        cloud_cover=CLOUD_COVER,
    )

    granules = earthaccess.search_data(**search_kwargs)
    if not granules:
        print(f"[WARN] Sem granules para id={sample_id}")
        continue

    download_granules_to(granules, sample_download_dir)

    # debug=True se quiser ver o que foi excluído
    band_map = collect_band_tifs(sample_download_dir, debug=False)
    if not band_map:
        print(f"[WARN] Nenhuma banda .tif válida encontrada para id={sample_id} em {sample_download_dir}")
        continue

    tokens = sort_tokens(product_key, list(band_map.keys()))

    chips_raw = []
    chips_norm = []
    channel_keys = []

    for token in tokens:
        tif = band_map[token]

        chip_raw = read_resampled_chip(
            tif=tif,
            lat=float(lat),
            lon=float(lon),
            chip_size_m=CHIP_SIZE_M,
            target_res_m=TARGET_RES_M
        )  # (20,20)

        chip_norm = normalize_01(chip_raw)  # (20,20) em 0..1

        chips_raw.append(chip_raw.astype(np.float32))
        chips_norm.append(chip_norm)
        channel_keys.append(f"{product_key}:{token}")

    stack_raw = np.stack(chips_raw, axis=-1)   # (20,20,C)
    stack_norm = np.stack(chips_norm, axis=-1) # (20,20,C)

    # Saída: raw/<classe>/<id>/
    out_dir = RAW_ROOT / str(classe) / str(sample_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "chip_raw.npy", stack_raw)
    np.save(out_dir / "chip_norm.npy", stack_norm)

    meta = {
        "sample_id": str(sample_id),
        "classe": str(classe),
        "lat": float(lat),
        "lon": float(lon),
        "chip_size_m": float(CHIP_SIZE_M),
        "target_res_m": float(TARGET_RES_M),
        "shape_raw": list(stack_raw.shape),
        "shape_norm": list(stack_norm.shape),
        "channels": channel_keys,  # ordem exata dos canais no stack
        "product": {"short_name": PRODUCT_SHORT, "version": PRODUCT_VERSION},
        "normalization": {"type": "p2p98_per_chip_per_band", "range": [0, 1]},
        "download_dir": str(sample_download_dir),
        "excluded_substrings": list(EXCLUDE_TIF_SUBSTRINGS),
        "search_kwargs": {
            "short_name": PRODUCT_SHORT,
            "version": PRODUCT_VERSION,
            "temporal": list(TEMPORAL),
            "count": COUNT,
            "day_night_flag": DAY_NIGHT_FLAG,
            "cloud_cover": list(CLOUD_COVER),
            "delta_deg": float(DELTA_DEG),
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    #break

print("Finalizado.")

import json
from pathlib import Path

import numpy as np

RAW_ROOT = Path("/content/raw")  # mesmo root do pipeline

def load_dataset_from_raw(
    raw_root: Path,
    chip_filename: str = "chip_norm.npy",
    meta_filename: str = "meta.json",
    fill_missing: float = 0.0,
    dtype=np.float32,
):
    """
    Carrega todos os chips_norm e prepara dataset "model-ready" com C fixo.

    Retorna:
      X: np.ndarray (N, H, W, C_global)  preenchendo canais ausentes com fill_missing
      y: np.ndarray (N,)                labels (classe) como string
      ids: list[str]                    sample_id
      channel_vocab: list[str]          lista global e ordenada de channel_keys
      metas: list[dict]                 metadados por amostra
    """
    # 1) Descobre todas as amostras válidas e constrói vocabulário global de canais
    samples = []
    channel_set = set()

    for meta_path in raw_root.rglob(meta_filename):
        sample_dir = meta_path.parent
        chip_path = sample_dir / chip_filename
        if not chip_path.exists():
            continue

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        channels = meta.get("channels", [])
        if not channels:
            continue

        # label/classe pode estar no meta ou no path; aqui usamos meta
        classe = meta.get("classe", sample_dir.parent.name)
        sample_id = meta.get("sample_id", sample_dir.name)

        samples.append(
            {
                "id": str(sample_id),
                "classe": str(classe),
                "chip_path": chip_path,
                "meta": meta,
            }
        )
        channel_set.update(channels)

    if not samples:
        raise RuntimeError(f"Nenhuma amostra encontrada em {raw_root} com {chip_filename} + {meta_filename}")

    # Ordena vocabulário global de canais (estável)
    channel_vocab = sorted(channel_set)
    ch_index = {ch: i for i, ch in enumerate(channel_vocab)}

    # 2) Descobre shape (H, W) e valida consistência
    first = np.load(samples[0]["chip_path"])
    if first.ndim != 3:
        raise ValueError(f"Esperava chip (H,W,C), achei shape={first.shape} em {samples[0]['chip_path']}")
    H, W, _ = first.shape

    # 3) Monta tensores finais (N,H,W,C_global) com canais faltantes preenchidos
    N = len(samples)
    Cg = len(channel_vocab)

    X = np.full((N, H, W, Cg), fill_missing, dtype=dtype)
    y = np.empty((N,), dtype=object)
    ids = []
    metas = []

    for i, s in enumerate(samples):
        chip = np.load(s["chip_path"]).astype(dtype)  # (H,W,C_local)
        if chip.shape[0] != H or chip.shape[1] != W:
            raise ValueError(
                f"Shape inconsistente: esperado {(H,W)}, veio {(chip.shape[0], chip.shape[1])} em {s['chip_path']}"
            )

        channels_local = s["meta"]["channels"]
        if len(channels_local) != chip.shape[-1]:
            raise ValueError(
                f"Meta/channels não bate com C do chip em {s['chip_path']}: "
                f"len(channels)={len(channels_local)} vs C={chip.shape[-1]}"
            )

        # coloca cada canal local no lugar correto do vocabulário global
        for j, ch in enumerate(channels_local):
            X[i, :, :, ch_index[ch]] = chip[:, :, j]

        y[i] = s["classe"]
        ids.append(s["id"])
        metas.append(s["meta"])

    return X, y, ids, channel_vocab, metas


# -------------------------
# USO
# -------------------------
X, y, ids, channel_vocab, metas = load_dataset_from_raw(RAW_ROOT)

print("X shape:", X.shape)   # (N, 20, 20, C_global)
print("y shape:", y.shape)   # (N,)
print("num channels (global):", len(channel_vocab))
print("classes:", sorted(set(y.tolist())) if hasattr(y, "tolist") else sorted(set(y)))