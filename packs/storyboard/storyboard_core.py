"""The storyboard sheets: numbered stills under the script's title, alone and beside the script.

Plain Python + Pillow + numpy (no ComfyUI imports), so every step can be tested on its own.
"""
import math
import os
import re

from PIL import Image, ImageDraw, ImageFont

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")

# ---------------------------------------------------------------------------------------------------------------
# Script text
# ---------------------------------------------------------------------------------------------------------------

SUPER_RE = re.compile(r"^\s*(?:supers?|super\s*\d+|title card|end card|end super|on[- ]screen(?: text)?|text on screen)"
                      r"\s*[:\-–—]\s*(.+?)\s*$", re.I)
TITLE_LINE_RE = re.compile(r"^\s*[“\"‘'«]?(?P<t>[^“”\"]{1,80}?)[”\"’'»]?\s*"
                           r"[:：]\s*\d{1,3}\s*(?:s|sec|secs|seconds|\")?\s*$", re.I)


def split_paragraphs(text):
    """Paragraphs of a script: blank lines separate them; line breaks inside one become spaces."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    paras = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    return [re.sub(r"[ \t]{2,}", " ", p) for p in paras if p]


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _find_paragraph(paras, text):
    key = _norm(text)
    if not key:
        return None
    for i, p in enumerate(paras):
        if key in _norm(p):
            return i
    return None


# ---------------------------------------------------------------------------------------------------------------
# What the language model wrote: the shot times in its video prompt, and its sheet notes
# ---------------------------------------------------------------------------------------------------------------

TIME_RE = re.compile(r"\[\s*(\d+(?:\.\d+)?)\s*s?\s*[-–—]\s*(\d+(?:\.\d+)?)\s*s?\s*\]")
NUMS_RE = re.compile(r"(\d+)\s*(?:[-–—]|to)\s*(\d+)|(\d+)")


def shot_times(video_prompt):
    """[(start, end)] in seconds of every timed shot line ("[2-4s] Shot 2 ...") in the prompt, in order."""
    return [(float(a), float(b)) for a, b in TIME_RE.findall(video_prompt or "")]


def _numbers(text):
    out = []
    for a, b, c in NUMS_RE.findall(text):
        if c:
            out.append(int(c))
        else:
            lo, hi = int(a), int(b)
            out.extend(range(lo, hi + 1) if 0 <= hi - lo <= 50 else [lo, hi])
    return out


def _match_paragraph(paras, quote, start):
    """The paragraph that opens with (else contains) the quoted words, looking from `start` onwards first."""
    key = _norm(quote)
    if not key:
        return None
    order = list(range(start, len(paras))) + list(range(start))
    for test in (lambda p: _norm(p).startswith(key), lambda p: key in _norm(p)):
        for i in order:
            if test(paras[i]):
                return i
    return None


SUPER_MARK_RE = re.compile(r"\b(?:supers?|super\s*\d+|title card|end card|end super|on[- ]screen(?: text)?|text on screen)"
                           r"\s*[:\-–—]", re.I)


def _resplit_flat(text, notes):
    """A script that arrived as one line (its line breaks lost on the way): cut it back into paragraphs where the
    language model's notes say paragraphs open, and before every SUPER line."""
    cuts, pos = {0}, 0
    for raw in (notes or "").splitlines():
        if "|" not in raw:
            continue
        words = re.findall(r"\w+", raw.split("|", 1)[1])[:6]
        if not words:
            continue
        m = re.compile(r"\W+".join(map(re.escape, words)), re.I).search(text, pos) or \
            re.compile(r"\W+".join(map(re.escape, words)), re.I).search(text)
        if m:
            cuts.add(m.start()); pos = m.end()
    cuts |= {m.start() for m in SUPER_MARK_RE.finditer(text)}
    edges = sorted(cuts) + [len(text)]
    paras = [text[a:b].strip() for a, b in zip(edges, edges[1:])]
    return [p for p in paras if p] or [text]


def read_notes(script, notes, video_prompt=""):
    """What the sheet needs, from the script and the language model's sheet notes, one line each:
        Title: <the script's own title; empty when it has none>
        <shot numbers> | <the paragraph's opening words>        e.g.  2, 3 | We see a woman in her 50s
        hide | <opening words of a paragraph left off the sheet>     (none | ... = shown, no shot)
    Each shot's times come from the video prompt's "[a-bs]" lines, so detected shots can be matched to them."""
    paras = split_paragraphs(script)
    if len(paras) == 1 and "\n" not in (script or "").strip():
        paras = _resplit_flat(paras[0], notes)
    title, shot_para, hidden, last = "", {}, set(), 0
    for raw in (notes or "").splitlines():
        line = raw.strip().strip("`*").strip()
        m = re.match(r"title\s*[:\-–—]\s*(.*)$", line, re.I)
        if m:
            title = m.group(1).strip().strip("“”\"'")
            continue
        if "|" not in line:
            continue
        left, quote = (s.strip() for s in line.split("|", 1))
        i = _match_paragraph(paras, quote, last)
        if i is None:
            continue
        last = i
        if left.lower().startswith("hide"):
            hidden.add(i)
            continue
        for n in _numbers(left):
            shot_para.setdefault(n, i)
    if not title:
        for p in paras[:3]:
            m = TITLE_LINE_RE.match(p)
            if m:
                title = m.group("t").strip()
                break
    hidden |= {i for i, p in enumerate(paras) if TITLE_LINE_RE.match(p)}
    if len(hidden) >= len(paras):  # never leave the script column empty
        hidden = set()
    times = shot_times(video_prompt)
    shots = []
    for n in range(1, max(list(shot_para) + [len(times), 0]) + 1):
        t0, t1 = times[n - 1] if n <= len(times) else (None, None)
        shots.append({"paragraph": shot_para.get(n), "start": t0, "end": t1})
    supers = [i for i, p in enumerate(paras) if SUPER_RE.match(p)]
    return {"title": title, "paragraphs": paras, "hidden": sorted(hidden), "shots": shots, "supers": supers}


# ---------------------------------------------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------------------------------------------

_font_cache = {}


def font(weight, size):
    size = max(6, int(size))
    key = (weight, size)
    if key not in _font_cache:
        path = os.path.join(FONT_DIR, f"Roboto-{weight}.ttf")
        try:
            _font_cache[key] = ImageFont.truetype(path, size)
        except OSError:
            _font_cache[key] = ImageFont.load_default(size=size)
    return _font_cache[key]


# ---------------------------------------------------------------------------------------------------------------
# Sheets
# ---------------------------------------------------------------------------------------------------------------

THEMES = {
    "dark": dict(bg=(17, 17, 17), fg=(240, 240, 238), muted=(150, 150, 146), rule=(48, 48, 48),
                 badge=(0, 0, 0, 170), badge_fg=(255, 255, 255), pill=(232, 230, 224, 255), pill_fg=(17, 17, 17)),
    "light": dict(bg=(247, 246, 243), fg=(24, 24, 24), muted=(120, 118, 112), rule=(222, 219, 212),
                  badge=(20, 20, 20, 190), badge_fg=(255, 255, 255), pill=(20, 20, 20, 255), pill_fg=(255, 255, 255)),
}


def best_grid(n, aw, ah, aspect, gap):
    """(cell width, columns, rows) with the largest cell of the frame's aspect inside aw x ah; full rows win
    when their cell is nearly as big."""
    opts = []
    for cols in range(1, n + 1):
        rows = math.ceil(n / cols)
        cw = min((aw - gap * (cols - 1)) / cols, (ah - gap * (rows - 1)) / rows * aspect)
        if cw > 0:
            opts.append((cw, cols, rows, cols * rows - n))
    top = max(o[0] for o in opts)
    full = [o for o in opts if o[3] == 0 and o[0] >= 0.9 * top]
    return max(full or opts, key=lambda o: o[0])[:3]


def draw_grid(canvas, tiles, box, t, gap, valign="center"):
    x0, y0, aw, ah = box
    aspect = tiles[0].width / tiles[0].height
    cw, cols, rows = best_grid(len(tiles), aw, ah, aspect, gap)
    cw = int(cw)
    ch = int(cw / aspect)
    gw, gh = cols * cw + (cols - 1) * gap, rows * ch + (rows - 1) * gap
    ox = x0 + (aw - gw) // 2
    oy = y0 + ((ah - gh) // 2 if valign == "center" else 0)
    over = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(over)
    fs = max(18, int(cw * 0.045))
    bf = font("Medium", fs)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        x, y = ox + c * (cw + gap), oy + r * (ch + gap)
        canvas.paste(tile.convert("RGB").resize((cw, ch), Image.LANCZOS), (x, y))
        label = str(i + 1)
        pad = int(fs * 0.45)
        bw, bh = int(max(od.textlength(label, font=bf) + 2 * pad, fs * 1.7)), int(fs * 1.7)
        m = int(fs * 0.55)
        od.rounded_rectangle((x + m, y + m, x + m + bw, y + m + bh), radius=bh // 2, fill=t["badge"])
        od.text((x + m + bw / 2, y + m + bh / 2), label, font=bf, fill=t["badge_fg"], anchor="mm")
    canvas.paste(Image.alpha_composite(canvas.convert("RGBA"), over).convert("RGB"))


def _wrap(d, text, f, width):
    words, lines, line = text.split(" "), [], ""
    for w in words:
        trial = (line + " " + w).strip()
        if d.textlength(trial, font=f) <= width:
            line = trial
            continue
        if line:
            lines.append(line)
        while d.textlength(w, font=f) > width:  # very long tokens (links)
            k = len(w)
            while k > 1 and d.textlength(w[:k], font=f) > width:
                k -= 1
            lines.append(w[:k])
            w = w[k:]
        line = w
    if line:
        lines.append(line)
    return lines


def _layout_script(d, paras, bold, width, size):
    body, strong = font("Regular", size), font("Medium", size)
    lh, pg = int(size * 1.45), int(size * 0.8)
    out, tops, h = [], [], 0
    for i, p in enumerate(paras):
        f = strong if i in bold else body
        tops.append(h)
        for ln in _wrap(d, p, f, width):
            out.append((ln, f, h))
            h += lh
        h += pg
    return out, h - pg, tops


def shot_labels(tile_paragraphs):
    """{paragraph: '2' | '2–3' | '2, 5'} from each tile's paragraph (None = no label)."""
    by = {}
    for i, p in enumerate(tile_paragraphs):
        if p is not None:
            by.setdefault(p, []).append(i + 1)
    out = {}
    for p, ns in by.items():
        runs, start = [], ns[0]
        for a, b in zip(ns, ns[1:] + [None]):
            if b != a + 1:
                runs.append(str(start) if start == a else f"{start}–{a}")
                start = b
        out[p] = ", ".join(runs)
    return out


def draw_script(canvas, paras, bold, box, t, tile_paragraphs=None, gutter=0):
    x0, y0, aw, ah = box
    d = ImageDraw.Draw(canvas)
    tx, tw = x0 + gutter, aw - gutter
    lo, hi, best = 10, 80, None
    while lo <= hi:  # the largest text size that fits
        mid = (lo + hi) // 2
        lines, h, tops = _layout_script(d, paras, bold, tw, mid)
        if h <= ah:
            best = (mid, lines, tops)
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        best = (10,) + tuple(_layout_script(d, paras, bold, tw, 10)[::2])
    size, lines, tops = best
    for ln, f, yy in lines:
        if yy + size <= ah:
            d.text((tx, y0 + yy), ln, font=f, fill=t["fg"])
    if tile_paragraphs:
        over = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(over)
        bf, bh = font("Medium", int(size * 0.85)), int(size * 1.4)
        for p, label in shot_labels(tile_paragraphs).items():
            if p >= len(tops) or tops[p] + size > ah:
                continue
            bw = int(max(od.textlength(label, font=bf) + size * 0.9, bh))
            bx, by = tx - int(size * 0.7) - bw, y0 + tops[p] + int(size * 0.64) - bh // 2
            od.rounded_rectangle((bx, by, bx + bw, by + bh), radius=bh // 2, fill=t["pill"])
            od.text((bx + bw / 2, by + bh / 2), label, font=bf, fill=t["pill_fg"], anchor="mm")
        canvas.paste(Image.alpha_composite(canvas.convert("RGBA"), over).convert("RGB"))


def tile_paragraphs(storyboard, n_shot_tiles, cut_list=None, n_cards=0):
    """Script paragraph of every tile. Shots: in order when as many were found as planned; otherwise each
    detected shot takes the planned shot it overlaps most in time (an extra cut shares its shot's paragraph).
    End cards, after the shots: the script's on-screen lines (SUPER: ...) in order."""
    plan = storyboard.get("shots") or []
    scenes = (cut_list or {}).get("scenes") or []
    timed = bool(plan) and all(p.get("start") is not None for p in plan)
    if len(plan) == n_shot_tiles or not (timed and len(scenes) == n_shot_tiles):
        out = [plan[i]["paragraph"] if i < len(plan) else None for i in range(n_shot_tiles)]
    else:
        fps = float(cut_list.get("fps") or 24.0)
        first = (cut_list.get("source_frames") or [1])[0]
        out = []
        for sc in scenes:
            t0, t1 = (sc["start_frame"] - first) / fps, (sc["end_frame"] - first + 1) / fps
            best, best_ov = None, 0.0
            for p in plan:
                ov = min(t1, p["end"]) - max(t0, p["start"])
                if ov > best_ov:
                    best, best_ov = p, ov
            out.append(best["paragraph"] if best else None)
    supers = storyboard.get("supers") or []
    return out + [supers[k] if k < len(supers) else None for k in range(n_cards)]


def compose(tiles, storyboard, tile_paragraphs, layout="full", theme="dark", width=3840):
    """A 16:9 sheet: header ("<Title> · Storyboard" or "Storyboard"), numbered tiles; with layout "script"
    the tiles fill the left half and the script the right half, each paragraph marked with its shot numbers."""
    t = THEMES.get(theme, THEMES["dark"])
    W = int(width)
    H = W * 9 // 16
    s = W / 3840
    canvas = Image.new("RGB", (W, H), t["bg"])
    d = ImageDraw.Draw(canvas)
    M, gap = int(110 * s), int(28 * s)
    hy, ts = int(78 * s), int(84 * s)
    tf, sf = font("Bold", ts), font("Light", ts)
    title = (storyboard.get("title") or "").strip()
    x = M
    if title:
        d.text((x, hy), title, font=tf, fill=t["fg"])
        x += d.textlength(title, font=tf)
        sep = "  ·  "
        d.text((x, hy), sep, font=sf, fill=t["muted"])
        x += d.textlength(sep, font=sf)
        d.text((x, hy), "Storyboard", font=sf, fill=t["muted"])
    else:
        d.text((x, hy), "Storyboard", font=tf, fill=t["fg"])
    ry = hy + int(ts * 1.55)
    d.line((M, ry, W - M, ry), fill=t["rule"], width=max(2, int(3 * s)))
    top, bottom = ry + int(64 * s), H - M
    if layout == "full":
        draw_grid(canvas, tiles, (M, top, W - 2 * M, bottom - top), t, gap)
        return canvas
    half = W // 2
    draw_grid(canvas, tiles, (M, top, half - M - int(50 * s), bottom - top), t, gap, valign="top")
    d.line((half, top, half, bottom), fill=t["rule"], width=max(2, int(3 * s)))
    paras_all = storyboard.get("paragraphs") or []
    hidden = set(storyboard.get("hidden") or [])
    shown = [i for i in range(len(paras_all)) if i not in hidden]
    remap = {old: new for new, old in enumerate(shown)}
    paras = [paras_all[i] for i in shown]
    bold = {remap[i] for i in storyboard.get("supers") or [] if i in remap}
    bold |= {i for i, p in enumerate(paras) if SUPER_RE.match(p)}
    labels = [remap.get(p) if p is not None else None for p in tile_paragraphs]
    has_labels = any(p is not None for p in labels)
    lx = half + int(90 * s)
    gutter = int(150 * s) if has_labels else 0
    # "Script" sits in the header row, in the same style as "Storyboard", over the script text's left edge.
    d.text((lx + gutter, hy), "Script", font=sf, fill=t["muted"])
    sy = top
    if paras:
        draw_script(canvas, paras, bold, (lx, sy, W - M - lx, bottom - sy), t, labels if has_labels else None,
                    gutter)
    return canvas
