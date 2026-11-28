"""Bộ icon minh họa màu (flat, viền nâu, có bóng) cho menu và thẻ số liệu.

SVG vẽ tay trong code, không cần file ảnh. Menu (segmented_control của Streamlit) chỉ nhận icon
Material, nên icon minh họa được gắn bằng CSS background (data URI) đè lên ô icon của từng mục.
"""
from __future__ import annotations

from urllib.parse import quote

_INK = "#4A3A35"
_S = f'stroke="{_INK}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"'

# Mỗi hình vẽ trên khung 48x48. Bóng đổ nhẹ = elip mờ dưới đáy.
_SHADOW = '<ellipse cx="24" cy="44" rx="15" ry="2.6" fill="#3B2F2F" opacity=".12"/>'

ILLUS: dict[str, str] = {
    # Gia sư AI: hai bong bóng chat
    "chat": _SHADOW
    + f'<path d="M6 10a5 5 0 0 1 5-5h18a5 5 0 0 1 5 5v11a5 5 0 0 1-5 5H16l-6 5v-5.3A5 5 0 0 1 6 21Z" fill="#B9A4FF" {_S}/>'
    + '<path d="M10 9.5h12" stroke="#fff" stroke-width="2" stroke-linecap="round" opacity=".7"/>'
    + f'<path d="M18 22a4 4 0 0 1 4-4h16a4 4 0 0 1 4 4v10a4 4 0 0 1-4 4v4.5L33 36H22a4 4 0 0 1-4-4Z" fill="#FFFFFF" {_S}/>'
    + '<circle cx="24.5" cy="27" r="1.9" fill="#E4749B"/><circle cx="30" cy="27" r="1.9" fill="#F0A35E"/>'
    + '<circle cx="35.5" cy="27" r="1.9" fill="#4FBF8F"/>',
    # Ôn hôm nay: lịch có dấu tick
    "calendar": _SHADOW
    + f'<rect x="7" y="9" width="34" height="31" rx="5" fill="#FFFFFF" {_S}/>'
    + f'<path d="M7 14a5 5 0 0 1 5-5h24a5 5 0 0 1 5 5v5H7Z" fill="#FF8FA8" {_S}/>'
    + f'<path d="M16 5v8M32 5v8" {_S}/>'
    + '<rect x="12" y="23" width="5" height="4" rx="1.2" fill="#F3E4D6"/><rect x="21.5" y="23" width="5" height="4" rx="1.2" fill="#F3E4D6"/>'
    + '<rect x="12" y="31" width="5" height="4" rx="1.2" fill="#F3E4D6"/>'
    + f'<circle cx="32" cy="31" r="6" fill="#4FBF8F" {_S}/>'
    + '<path d="m29.3 31 1.9 1.9 3.6-3.8" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>',
    # Bản đồ năng lực: bản đồ gấp + ghim
    "map": _SHADOW
    + f'<path d="M5 12l12-4 14 4 12-4v28l-12 4-14-4-12 4Z" fill="#CFE3FF" {_S}/>'
    + '<path d="M17 8v28l14 4V12Z" fill="#A9CCF7"/>'
    + f'<path d="M5 12l12-4 14 4 12-4v28l-12 4-14-4-12 4Z" fill="none" {_S}/><path d="M17 8v28M31 12v28" {_S}/>'
    + '<path d="M9 30c4-1 6-6 10-5s5 4 9 2" fill="none" stroke="#4A3A35" stroke-width="1.6" stroke-dasharray="2 2.4" stroke-linecap="round"/>'
    + '<path d="M9 18l5-2 2 4-5 2Z" fill="#7ED3A8"/>'
    + f'<path d="M36 5a6 6 0 0 1 6 6c0 4.5-6 11-6 11s-6-6.5-6-11a6 6 0 0 1 6-6Z" fill="#FF6B6B" {_S}/>'
    + '<circle cx="36" cy="11" r="2.2" fill="#fff"/>',
    # Luyện tập: bảng kẹp giấy + bút chì
    "quiz": _SHADOW
    + f'<rect x="8" y="8" width="27" height="33" rx="4" fill="#FFE2B8" {_S}/>'
    + f'<rect x="12" y="12" width="19" height="26" rx="2" fill="#FFFFFF" {_S}/>'
    + f'<rect x="16" y="5" width="11" height="6" rx="2" fill="#C8763A" {_S}/>'
    + '<path d="m15 18 1.6 1.6 2.8-3" fill="none" stroke="#4FBF8F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    + '<path d="M22 18h6" stroke="#E6CDB6" stroke-width="2.4" stroke-linecap="round"/>'
    + '<path d="m15 25 1.6 1.6 2.8-3" fill="none" stroke="#4FBF8F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    + '<path d="M22 25h6" stroke="#F0A35E" stroke-width="2.4" stroke-linecap="round"/>'
    + '<rect x="15" y="30.5" width="3.5" height="3.5" rx=".8" fill="none" stroke="#C9B3A3" stroke-width="1.6"/>'
    + '<path d="M22 32.3h5" stroke="#E6CDB6" stroke-width="2.4" stroke-linecap="round"/>'
    + f'<path d="m31 37 9-15 4 2.4-9 15-4.6 1.6Z" fill="#FFC857" {_S}/>'
    + '<path d="m40 22 1-1.6a2.3 2.3 0 0 1 4 2.4l-1 1.6Z" fill="#FF8FA8" stroke="#4A3A35" stroke-width="2" stroke-linejoin="round"/>',
    # Phòng Lab: bình thí nghiệm
    "flask": _SHADOW
    + f'<path d="M19 5h10M20 5v11L9 35a4 4 0 0 0 3.5 6h23A4 4 0 0 0 39 35L28 16V5" fill="#FFFFFF" {_S}/>'
    + f'<path d="M13.6 28h20.8L39 35a4 4 0 0 1-3.5 6h-23A4 4 0 0 1 9 35Z" fill="#7ED3A8" {_S}/>'
    + '<path d="M15 33.5h7" stroke="#fff" stroke-width="2" stroke-linecap="round" opacity=".8"/>'
    + '<circle cx="27" cy="34" r="2" fill="#fff" opacity=".85"/><circle cx="31" cy="23" r="1.8" fill="#B9A4FF"/>'
    + '<circle cx="34" cy="14" r="2.6" fill="#FF8FA8"/><circle cx="39" cy="9" r="1.6" fill="#FFC857"/>',
    # Tài liệu: sách mở + đánh dấu
    "book": _SHADOW
    + f'<path d="M4 11c7-2 14-1 20 3v27c-6-4-13-5-20-3Z" fill="#FFFFFF" {_S}/>'
    + f'<path d="M44 11c-7-2-14-1-20 3v27c6-4 13-5 20-3Z" fill="#FFF4E2" {_S}/>'
    + f'<path d="M3 13v27c7-2 14-1 21 3 7-4 14-5 21-3V13" fill="none" {_S}/>'
    + '<path d="M9 18c3-.6 6-.4 10 .8M9 23c3-.6 6-.4 10 .8M9 28c3-.6 6-.4 10 .8" stroke="#D9C2AE" stroke-width="1.8" stroke-linecap="round"/>'
    + '<path d="M29 18.8c3.5-1.1 6.5-1.3 10-.8M29 23.8c3.5-1.1 6.5-1.3 10-.8" stroke="#F0A35E" stroke-width="2.2" stroke-linecap="round"/>'
    + '<path d="M34 9v12l2.5-2 2.5 2V9.4" fill="#E4475F" stroke="#4A3A35" stroke-width="1.8" stroke-linejoin="round"/>',
    # Lộ trình & Số liệu: biểu đồ cột + mũi tên đi lên
    "chart": _SHADOW
    + f'<rect x="5" y="6" width="38" height="34" rx="6" fill="#FFFFFF" {_S}/>'
    + f'<rect x="11" y="27" width="6" height="8" rx="1.5" fill="#B9A4FF" {_S}/>'
    + f'<rect x="21" y="21" width="6" height="14" rx="1.5" fill="#FF8FA8" {_S}/>'
    + f'<rect x="31" y="15" width="6" height="20" rx="1.5" fill="#7ED3A8" {_S}/>'
    + '<path d="M10 21l8-6 6 3 11-8" fill="none" stroke="#F0A35E" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
    + '<path d="m31 9.5 4.6.3-.6 4.5" fill="none" stroke="#F0A35E" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>',
    # --- Thẻ số liệu ---
    # Trình độ: cúp
    "trophy": _SHADOW
    + f'<path d="M14 6h20v10a10 10 0 0 1-20 0Z" fill="#FFC857" {_S}/>'
    + f'<path d="M14 9H8a6 6 0 0 0 7 8M34 9h6a6 6 0 0 1-7 8" fill="none" {_S}/>'
    + f'<path d="M21 26h6l1 7h-8Z" fill="#F0A35E" {_S}/>'
    + f'<rect x="14" y="33" width="20" height="7" rx="2" fill="#C8763A" {_S}/>'
    + '<path d="m24 10 1.4 2.8 3 .4-2.2 2.1.5 3L24 16.9l-2.7 1.4.5-3-2.2-2.1 3-.4Z" fill="#fff"/>',
    # Độ chính xác: bia + phi tiêu
    "target": _SHADOW
    + f'<circle cx="22" cy="24" r="17" fill="#FFFFFF" {_S}/>'
    + '<circle cx="22" cy="24" r="12" fill="#FF8FA8"/><circle cx="22" cy="24" r="7.5" fill="#FFFFFF"/>'
    + '<circle cx="22" cy="24" r="3.5" fill="#E4475F"/>'
    + f'<circle cx="22" cy="24" r="17" fill="none" {_S}/>'
    + f'<path d="M22 24 40 8" {_S}/>'
    + '<path d="m37 6 6-1-1 6-3.4-1.6Z" fill="#7ED3A8" stroke="#4A3A35" stroke-width="1.8" stroke-linejoin="round"/>',
    # Lỗi tư duy: con bọ
    "bug": _SHADOW
    + f'<path d="M17 13a7 7 0 0 1 14 0Z" fill="#4A3A35" {_S}/>'
    + f'<ellipse cx="24" cy="27" rx="12" ry="14" fill="#FF6B6B" {_S}/>'
    + f'<path d="M24 13v28" {_S}/>'
    + '<circle cx="18.5" cy="24" r="2.4" fill="#4A3A35"/><circle cx="29.5" cy="24" r="2.4" fill="#4A3A35"/>'
    + '<circle cx="19" cy="33" r="2" fill="#4A3A35"/><circle cx="29" cy="33" r="2" fill="#4A3A35"/>'
    + f'<path d="M12 22H6M12 30H5M13 37l-5 3M36 22h6M36 30h7M35 37l5 3M20 8l-3-4M28 8l3-4" {_S}/>',
    # Đã luyện tập: vở + bút
    "notebook": _SHADOW
    + f'<rect x="9" y="5" width="26" height="35" rx="4" fill="#9ED0FF" {_S}/>'
    + f'<rect x="15" y="11" width="15" height="7" rx="1.6" fill="#FFFFFF" {_S}/>'
    + '<path d="M9 12h-3M9 20h-3M9 28h-3" stroke="#4A3A35" stroke-width="2.2" stroke-linecap="round"/>'
    + f'<path d="m30 39 10-16 4 2.4-10 16-4.8 1.4Z" fill="#FFC857" {_S}/>',
    # Chuỗi ngày học: ngọn lửa
    "flame": _SHADOW
    + f'<path d="M24 4c2 7 12 11 12 23a12 12 0 0 1-24 0c0-6 3-9 5-11 0 4 2 6 4 6-1-7 1-13 3-18Z" fill="#FF8A3D" {_S}/>'
    + '<path d="M24 22c1 4 6 6 6 11a6 6 0 0 1-12 0c0-3 2-5 3-6 0 2 1 3 2 3 0-3 0-6 1-8Z" fill="#FFC857"/>'
    + '<path d="M17 25c-.6 1.5-1 3-1 4.5" stroke="#fff" stroke-width="2" stroke-linecap="round" opacity=".7"/>',
}

# Thứ tự mục menu trong app.NAV_LABELS -> hình minh họa.
NAV_ILLUS = ["chat", "calendar", "map", "quiz", "flask", "book", "chart"]

# Tên icon nét cũ dùng trong thẻ KPI -> hình minh họa.
KPI_ILLUS = {
    "layers": "trophy",
    "check-circle": "target",
    "alert-triangle": "bug",
    "shield-alert": "bug",
    "book": "notebook",
    "flame": "flame",
}


def illus_svg(name: str, size: int = 40) -> str:
    body = ILLUS[name]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 48 48" '
        f'aria-hidden="true" style="flex:none;display:block">{body}</svg>'
    )


def _data_uri(name: str) -> str:
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48">{ILLUS[name]}</svg>'
    return "data:image/svg+xml;charset=utf8," + quote(svg, safe="")


def nav_icon_css() -> str:
    """CSS gắn hình minh họa vào ô icon của từng mục menu (thay glyph Material)."""
    sel = '.st-key-sc_nav div[data-testid="stButtonGroup"] [role="radiogroup"] button'
    rules = [
        # Ẩn glyph Material, phóng ô icon thành 36px để hình minh họa rõ nét.
        f'{sel} [data-testid="stIconMaterial"], {sel}[aria-checked="true"] [data-testid="stIconMaterial"]'
        "{font-size:0 !important;color:transparent !important;width:36px !important;min-width:36px !important;"
        "height:36px !important;box-shadow:none !important;border-radius:0 !important;}",
        f'{sel} span:has(> [data-testid="stIconMaterial"])'
        "{width:36px !important;min-width:36px !important;height:36px !important;margin-right:10px !important;}",
        f"{sel}:hover [data-testid=\"stIconMaterial\"]{{transform:scale(1.08) rotate(-4deg);transition:transform 160ms ease;}}",
    ]
    for i, name in enumerate(NAV_ILLUS, start=1):
        rules.append(
            f'.st-key-sc_nav [role="radiogroup"] button:nth-child({i}) [data-testid="stIconMaterial"]'
            f'{{background:url("{_data_uri(name)}") center/36px 36px no-repeat !important;}}'
        )
    return "\n".join(rules)
