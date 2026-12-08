"""
Ouranos 3.0 (#7): Online Architectural Web-RAG & OpenStreetMap Real-City Blueprint Retriever.

Opt-in per-request web retrieval via official public APIs (Wikipedia, Wikimedia Commons, OSM).
If a target endpoint returns a human-verification / CAPTCHA challenge, surfaces the URL cleanly
so the user can complete verification directly in their browser and retry:
  1. `search_architectural_references(query)`:
       - Queries Wikipedia (zh + en) for architectural facts (height, style, roof, materials).
       - Queries Wikimedia Commons API for clean high-res architectural photos.
       - Downloads clean thumbnails to cache -> feeds directly into DINOv2 + SigLIP2 + Artismix UI!
  2. `fetch_osm_city_white_model(place_or_latlon, radius_m, grid_size)`:
       - Queries Nominatim + OpenStreetMap Overpass API for real building polygon footprints & heights.
       - Rasterizes real city blocks into a crisp binary occupancy white-model `[S, S, S]` (64^3 / 96^3 /
         or large macro-blueprint grids) ready to feed straight into Stage B `VoxelPainter3D`!
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image


USER_AGENT = "ArtismixOuranosStudio/3.0 (Local Research Minecraft 3D Architect; polite-api)"
_SKIP_TITLE_WORDS = (
    "logo", "icon", "map", "plan", "diagram", "svg", "coat of arms", "flag",
    "signature", "portrait", "coin", "stamp", "poster", "badge", "seal", "locator",
)


class VerificationRequiredError(RuntimeError):
    """Raised when a remote endpoint presents a CAPTCHA / human-verification challenge for the user."""

    def __init__(self, url: str, reason: str = "目标站点触发了验证码/人机验证，请在浏览器中完成验证后重试。"):
        super().__init__(reason)
        self.url = url
        self.reason = reason


_CAPTCHA_HINTS = ("captcha", "verify you are human", "cf-turnstile", "g-recaptcha", "hcaptcha")


def _http_get_json(url: str, timeout: float = 10.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
    except urllib.error.HTTPError as e:
        if e.code in (403, 429):
            raise VerificationRequiredError(url) from e
        raise
    low = text[:2048].lower()
    if any(h in low for h in _CAPTCHA_HINTS) and not text.lstrip().startswith(("{", "[")):
        raise VerificationRequiredError(url)
    return json.loads(text)


def _http_post_json(url: str, data_bytes: bytes, timeout: float = 15.0) -> Any:
    req = urllib.request.Request(
        url, data=data_bytes,
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def _download_image(url: str, save_path: str, timeout: float = 12.0) -> Optional[Tuple[int, int]]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = im.size
        if min(w, h) < 160:
            return None
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        im.save(save_path, format="JPEG", quality=92)
        return w, h
    except Exception:
        return None


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _wiki_fetch_summary_and_thumb(query: str, lang: str = "en") -> Tuple[str, str, Optional[str]]:
    """Fetch Wikipedia page title, concise architectural summary, and primary photo URL."""
    try:
        q_enc = urllib.parse.quote(query)
        s_url = (
            f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={q_enc}&srlimit=1&format=json"
        )
        s_data = _http_get_json(s_url)
        hits = s_data.get("query", {}).get("search", [])
        if not hits:
            return "", "", None
        title = hits[0]["title"]
        t_enc = urllib.parse.quote(title)
        p_url = (
            f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=extracts|pageimages"
            f"&exintro=1&explaintext=1&exsentences=3&piprop=thumbnail&pithumbsize=640"
            f"&titles={t_enc}&format=json"
        )
        p_data = _http_get_json(p_url)
        pages = p_data.get("query", {}).get("pages", {})
        for page in pages.values():
            extract = (page.get("extract") or "").strip()
            thumb = (page.get("thumbnail") or {}).get("source")
            return title, extract, thumb
    except VerificationRequiredError:
        raise
    except Exception:
        pass
    return "", "", None


def _commons_search_photos(query: str, limit: int = 8) -> List[Dict[str, Any]]:
    """Search Wikimedia Commons for high-resolution architectural photographs."""
    out: List[Dict[str, Any]] = []
    try:
        q_enc = urllib.parse.quote(query)
        url = (
            "https://commons.wikimedia.org/w/api.php?action=query&generator=search"
            f"&gsrnamespace=6&gsrsearch={q_enc}&gsrlimit={limit}"
            "&prop=imageinfo&iiprop=url|size|mime&iiurlwidth=640&format=json"
        )
        data = _http_get_json(url)
        pages = data.get("query", {}).get("pages", {})
        for page in sorted(pages.values(), key=lambda x: x.get("index", 999)):
            title = str(page.get("title", ""))
            low = title.lower()
            if any(w in low for w in _SKIP_TITLE_WORDS):
                continue
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            ii = infos[0]
            mime = str(ii.get("mime", ""))
            if mime not in ("image/jpeg", "image/png"):
                continue
            w = int(ii.get("thumbwidth") or ii.get("width") or 0)
            h = int(ii.get("thumbheight") or ii.get("height") or 0)
            if min(w, h) < 200 or max(w, h) / max(1, min(w, h)) > 2.6:
                continue
            thumb_url = ii.get("thumburl") or ii.get("url")
            if thumb_url:
                out.append({"title": title.replace("File:", ""), "url": thumb_url, "width": w, "height": h, "source": "Wikimedia Commons"})
    except VerificationRequiredError:
        raise
    except Exception:
        pass
    return out


def search_architectural_references(
    query: str,
    cache_dir: str,
    max_images: int = 3,
) -> Dict[str, Any]:
    """
    Search public Wikipedia & Wikimedia Commons for architectural photos + concise structural facts.
    Returns dict with `title`, `summary`, `enhanced_prompt`, and downloaded `images`.
    """
    q = query.strip()
    slug = hashlib.md5(q.encode("utf-8")).hexdigest()[:12]
    out_dir = os.path.join(cache_dir, slug)

    # 1. Fetch Wikipedia summary & lead photo (prefer zh for Chinese queries, fallback en)
    langs = ("zh", "en") if _has_cjk(q) else ("en",)
    best_title, best_summary, lead_thumb = "", "", None
    verification_url: Optional[str] = None
    for lang in langs:
        try:
            t, s, th = _wiki_fetch_summary_and_thumb(q, lang=lang)
        except VerificationRequiredError as ve:
            verification_url = ve.url
            continue
        if t and not best_title:
            best_title = t
        if s and not best_summary:
            best_summary = s
        if th and not lead_thumb:
            lead_thumb = th
        if best_summary and lead_thumb:
            break

    # 2. Fetch additional clean exterior angles from Wikimedia Commons
    candidates: List[Dict[str, Any]] = []
    if lead_thumb:
        candidates.append({"title": best_title or q, "url": lead_thumb, "source": "Wikipedia"})
    search_q = best_title if best_title else q
    try:
        for c in _commons_search_photos(f"{search_q} architecture exterior", limit=8):
            if not any(x["url"] == c["url"] for x in candidates):
                candidates.append(c)
        if len(candidates) < max_images:
            for c in _commons_search_photos(search_q, limit=8):
                if not any(x["url"] == c["url"] for x in candidates):
                    candidates.append(c)
    except VerificationRequiredError as ve:
        verification_url = verification_url or ve.url

    # 3. Download clean verified thumbnails locally
    downloaded: List[Dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        if len(downloaded) >= max_images:
            break
        local_p = os.path.join(out_dir, f"ref_{idx}.jpg")
        if os.path.exists(local_p):
            try:
                with Image.open(local_p) as im:
                    wh = im.size
            except Exception:
                wh = _download_image(cand["url"], local_p)
        else:
            wh = _download_image(cand["url"], local_p)
        if wh is not None:
            downloaded.append({
                "title": cand["title"],
                "url": cand["url"],
                "local_path": os.path.abspath(local_p),
                "width": wh[0],
                "height": wh[1],
                "source": cand.get("source", "Web"),
            })

    # Compact prompt enrichment (fits cleanly within SigLIP2 64-token context)
    short_fact = re.sub(r"\s+", " ", best_summary)[:160].strip()
    enhanced_prompt = f"{q}. {short_fact}" if short_fact else q

    return {
        "query": q,
        "title": best_title or q,
        "summary": best_summary,
        "enhanced_prompt": enhanced_prompt,
        "images": downloaded,
        "needs_user_verification": bool(verification_url and not downloaded),
        "verification_url": verification_url,
        "message": "目标站点触发了验证码/人机验证，请在浏览器中完成验证后重试。" if (verification_url and not downloaded) else "",
    }


def _point_in_poly_grid(xs: np.ndarray, zs: np.ndarray, poly_x: np.ndarray, poly_z: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon over a 2D [H, W] grid."""
    inside = np.zeros_like(xs, dtype=bool)
    n = len(poly_x)
    j = n - 1
    for i in range(n):
        xi, zi = poly_x[i], poly_z[i]
        xj, zj = poly_x[j], poly_z[j]
        cond = ((zi > zs) != (zj > zs)) & (xs < (xj - xi) * (zs - zi) / ((zj - zi) + 1e-12) + xi)
        inside ^= cond
        j = i
    return inside


def rasterize_footprints_to_occupancy(
    polygons_with_heights: List[Tuple[List[Tuple[float, float]], float]],
    extent_m: float = 64.0,
    grid_xz: int = 64,
    grid_y: int = 64,
    meters_per_block: float = 1.0,
    ground_thickness: int = 1,
) -> np.ndarray:
    """
    Rasterize a list of `(local_xy_meters_polygon, height_meters)` building footprints into
    a crisp Minecraft binary occupancy white-model `bool [grid_xz, grid_y, grid_xz]`.
    Works at 64^3, 96^3, or full 1024x256x1024 Macro-to-Micro city blueprint scale!
    """
    occ = np.zeros((grid_xz, grid_y, grid_xz), dtype=bool)
    if ground_thickness > 0:
        occ[:, :ground_thickness, :] = True

    half_ext = extent_m * 0.5
    coords_1d = np.linspace(-half_ext, half_ext, grid_xz, dtype=np.float32)
    gx, gz = np.meshgrid(coords_1d, coords_1d, indexing="ij")

    for pts, h_m in polygons_with_heights:
        if len(pts) < 3:
            continue
        px = np.array([p[0] for p in pts], dtype=np.float32)
        pz = np.array([p[1] for p in pts], dtype=np.float32)
        # Fast bounding-box cull
        if px.max() < -half_ext or px.min() > half_ext or pz.max() < -half_ext or pz.min() > half_ext:
            continue
        mask2d = _point_in_poly_grid(gx, gz, px, pz)
        if not mask2d.any():
            continue
        h_vox = int(round(max(3.0, h_m) / max(0.25, meters_per_block)))
        y_top = min(grid_y, ground_thickness + h_vox)
        occ[:, ground_thickness:y_top, :][mask2d[:, None, :].repeat(y_top - ground_thickness, axis=1)] = True

    return occ


def fetch_osm_city_white_model(
    place_query: str,
    radius_m: float = 48.0,
    grid_size: int = 64,
    meters_per_block: float = 1.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Geocode a real-world place name via Nominatim, fetch actual building footprints & heights
    from OpenStreetMap Overpass API, and rasterize into a `grid_size^3` white-model occupancy grid!
    """
    q_enc = urllib.parse.quote(place_query.strip())
    geo = _http_get_json(
        f"https://nominatim.openstreetmap.org/search?q={q_enc}&format=json&limit=1",
        timeout=10.0,
    )
    if not geo:
        raise ValueError(f"OSM Nominatim could not locate: {place_query}")
    lat = float(geo[0]["lat"])
    lon = float(geo[0]["lon"])
    display = str(geo[0].get("display_name", place_query))

    overpass_q = (
        f"[out:json][timeout:12];"
        f"(way['building'](around:{int(radius_m)},{lat:.6f},{lon:.6f}););"
        f"out body;>;out skel qt;"
    )
    data = _http_post_json(
        "https://overpass-api.de/api/interpreter",
        urllib.parse.urlencode({"data": overpass_q}).encode("utf-8"),
        timeout=18.0,
    )
    nodes: Dict[int, Tuple[float, float]] = {}
    for el in data.get("elements", []):
        if el.get("type") == "node":
            nodes[int(el["id"])] = (float(el["lat"]), float(el["lon"]))

    m_per_lat = 111320.0
    m_per_lon = 111320.0 * math.cos(math.radians(lat))
    polys: List[Tuple[List[Tuple[float, float]], float]] = []
    for el in data.get("elements", []):
        if el.get("type") != "way":
            continue
        nds = el.get("nodes", [])
        pts = []
        for nid in nds:
            if nid in nodes:
                nlat, nlon = nodes[nid]
                pts.append(((nlon - lon) * m_per_lon, -(nlat - lat) * m_per_lat))
        if len(pts) < 3:
            continue
        tags = el.get("tags", {})
        h_m = 10.0
        if "height" in tags:
            m = re.search(r"[0-9]+(?:\.[0-9]+)?", str(tags["height"]))
            if m:
                h_m = float(m.group(0))
        elif "building:levels" in tags:
            m = re.search(r"[0-9]+(?:\.[0-9]+)?", str(tags["building:levels"]))
            if m:
                h_m = float(m.group(0)) * 3.4
        polys.append((pts, h_m))

    occ = rasterize_footprints_to_occupancy(
        polys,
        extent_m=grid_size * meters_per_block,
        grid_xz=grid_size,
        grid_y=grid_size,
        meters_per_block=meters_per_block,
    )
    return occ, {"place": display, "lat": lat, "lon": lon, "buildings_found": len(polys), "solid_voxels": int(occ.sum())}


class WebArchRefResult:
    def __init__(self, image_paths: List[str], summary: str, title: str, raw: Dict[str, Any]):
        self.image_paths = image_paths
        self.summary = summary
        self.title = title
        self.raw = raw


def fetch_web_arch_reference(
    query: str,
    max_images: int = 3,
    download_dir: Optional[str] = None,
) -> WebArchRefResult:
    """Convenience wrapper around `search_architectural_references` returning `.image_paths` & `.summary`."""
    res = search_architectural_references(query, max_images=max_images, cache_dir=download_dir or "studio_outputs/web_rag_cache")
    imgs = [it["local_path"] for it in res.get("images", []) if os.path.exists(it.get("local_path", ""))]
    return WebArchRefResult(image_paths=imgs, summary=res.get("summary", ""), title=res.get("title", query), raw=res)
