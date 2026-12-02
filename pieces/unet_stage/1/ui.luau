--!strict

-- Stable Diffusion 1.5 U-Net 3-D stage UI piece.
-- Renders the single Model 3D panel with 18 U-Net slabs (via unet_slabs@1),
-- two-column de-overlapped knee-leader labels, live XYZ orientation gizmo,
-- bottom-left guided x0 preview, continuous evaluation scrub bar, and
-- bottom-right pinned/hovered slab readout card.

local SLAB_COUNT = 18
local MAX_TILE_CELLS = 4096

-- Palette tokens matching site/unet.js and Caliper's warm dark surfaces.
local COL_BG_CARD = theme.rgba(24, 23, 21, 240)
local COL_BG_SUBTLE = theme.rgba(30, 29, 25, 235)
local COL_BORDER = theme.rgba(61, 60, 57, 255)
local COL_BORDER_SOFT = theme.rgba(57, 56, 52, 255)
local COL_LEADER = theme.rgba(72, 69, 64, 230)
local COL_BRONZE = theme.rgba(179, 139, 89, 255)
local COL_BRONZE_DIM = theme.rgba(179, 139, 89, 150)
local COL_TEXT_BRIGHT = theme.rgba(239, 236, 231, 255)
local COL_TEXT_ATTN = theme.rgba(213, 212, 208, 255)
local COL_TEXT_MUTED = theme.rgba(165, 164, 162, 255)
local COL_TEXT_FAINT = theme.rgba(124, 122, 118, 255)
local COL_TRACK_BG = theme.rgba(40, 39, 36, 255)
local COL_LIVE_TEAL = theme.rgba(90, 166, 159, 255)

-- Orientation gizmo colors matching site/unet.js GZ.
local COL_GZ_DISC = theme.rgba(30, 29, 25, 228)
local COL_GZ_RING = theme.rgba(57, 56, 52, 255)
local COL_GZ_X = theme.rgba(103, 67, 78, 255)
local COL_GZ_X_LINE = theme.rgba(136, 90, 103, 255)
local COL_GZ_X_NEG = theme.rgba(123, 102, 107, 255)
local COL_GZ_Y = theme.rgba(90, 166, 159, 255)
local COL_GZ_Y_LINE = theme.rgba(123, 170, 164, 255)
local COL_GZ_Y_NEG = theme.rgba(78, 88, 87, 255)
local COL_GZ_Z = theme.rgba(95, 120, 162, 255)
local COL_GZ_Z_LINE = theme.rgba(88, 111, 143, 255)
local COL_GZ_Z_NEG = theme.rgba(70, 77, 83, 255)

-- Slab specifications (kept in small flat arrays well below lint numeric caps).
local SLAB_NAMES: { string } = {
	"latent",
	"conv_in",
	"down0",
	"down0.downsample",
	"down1",
	"down1.downsample",
	"down2",
	"down2.downsample",
	"down3",
	"mid",
	"up0",
	"up0.upsample",
	"up1",
	"up1.upsample",
	"up2",
	"up2.upsample",
	"up3",
	"conv_out",
}

local SLAB_RES: { number } = {
	64, 64, 64, 32, 32, 16, 16, 8, 8, 8, 8, 16, 16, 32, 32, 64, 64, 64,
}
local SLAB_CH: { number } = {
	4, 320, 320, 320, 640, 640, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 640, 640, 320, 4,
}
local SLAB_ARM: { string } = {
	"L", "L", "L", "L", "L", "L", "L", "L", "L", "M", "R", "R", "R", "R", "R", "R", "R", "R",
}
local SLAB_RANK: { number } = {
	0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 8, 7, 6, 5, 4, 3, 2, 0,
}
local SLAB_ATTN: { number } = {
	0, 0, 2, 0, 2, 0, 2, 0, 0, 1, 0, 0, 3, 0, 3, 0, 3, 0,
}

-- Prompt content words for 16x16 cross-attention weight readout (down2 / up1).
local PROMPT_WORDS: { string } = {
	"a", "coral", "reef", "underwater", "photograph", "soft", "light",
}
local PROMPT_TOKEN_IDX: { number } = {
	1, 2, 3, 5, 6, 8, 9,
}

-- Invisible bounding segment anchors so SceneTree bounds encompass the full U-Net AABB
-- and prevent Orbit near/far clipping without drawing visible pixels or pick IDs.
local BOUNDS_XS: { number } = { -4.6, 4.6 }
local BOUNDS_YS: { number } = { -6.8, 3.4 }
local BOUNDS_ZS: { number } = { -1.8, 1.8 }

-- Procedurally computed exact slab layout matching unet_slabs/1/draw.wgsl & site/unet.js.
local SLAB_OFFSETS: { number } = table.create(SLAB_COUNT, 0)
local SLAB_S: { number } = table.create(SLAB_COUNT, 0.0)
local SLAB_H: { number } = table.create(SLAB_COUNT, 0.0)
local SLAB_EX: { number } = table.create(SLAB_COUNT, 0.0)
local SLAB_EY: { number } = table.create(SLAB_COUNT, 0.0)
local SLAB_CY: { number } = table.create(SLAB_COUNT, 0.0)
local SLAB_SY: { number } = table.create(SLAB_COUNT, 0.0)
local SLAB_LABELS: { string } = table.create(SLAB_COUNT, "")

do
	local S64 = 2.6
	local UNIT = 0.06
	local PLANE_H = 0.006
	local ARM_X = 2.95
	local SPACING_EL = math.rad(28.0)

	local offset = 0
	for i = 1, SLAB_COUNT do
		local res = SLAB_RES[i]
		local ch = SLAB_CH[i]
		local arm = SLAB_ARM[i]
		SLAB_OFFSETS[i] = offset
		offset += res * res
		SLAB_S[i] = S64 * (res / 64.0)
		SLAB_H[i] = if ch == 4 then PLANE_H else (ch / 320.0) * UNIT
		SLAB_EX[i] = if arm == "L" then -ARM_X elseif arm == "R" then ARM_X else 0.0
		local tag = if SLAB_ATTN[i] > 0 then "  attn" else ""
		SLAB_LABELS[i] = string.format("%s  %d·%d²%s", SLAB_NAMES[i], ch, res, tag)
	end

	local K = math.tan(SPACING_EL) * 0.92
	local C = 0.12
	local level_y: { number } = table.create(10, 0.0)
	level_y[1] = 0.0
	for d = 0, 8 do
		local need = 0.3
		for _, arm in { "L", "R", "M" } do
			local a_idx = 0
			local a_rank = -1
			local b_idx = 0
			for i = 1, SLAB_COUNT do
				local ia = SLAB_ARM[i]
				local ir = SLAB_RANK[i]
				if (ia == arm or ia == "M") and ir <= d and ir > a_rank then
					a_rank = ir
					a_idx = i
				end
				if (ia == arm or (arm ~= "M" and ia == "M")) and ir == d + 1 then
					b_idx = i
				end
			end
			if a_idx > 0 and b_idx > 0 then
				local sep = K * (SLAB_S[a_idx] + SLAB_S[b_idx]) * 0.5 + C + (SLAB_H[b_idx] + SLAB_H[a_idx]) * 0.5
				if sep > need then
					need = sep
				end
			end
		end
		level_y[d + 2] = level_y[d + 1] - need
	end

	for i = 1, SLAB_COUNT do
		SLAB_EY[i] = level_y[SLAB_RANK[i] + 1] + 3.0
	end

	local order: { number } = table.create(SLAB_COUNT, 0)
	for i = 1, SLAB_COUNT do
		order[i] = i
	end
	local function arm_ord(a: string): number
		if a == "L" then
			return 0
		elseif a == "R" then
			return 1
		end
		return 2
	end
	table.sort(order, function(a: number, b: number): boolean
		if SLAB_RANK[a] ~= SLAB_RANK[b] then
			return SLAB_RANK[a] < SLAB_RANK[b]
		end
		return arm_ord(SLAB_ARM[a]) < arm_ord(SLAB_ARM[b])
	end)

	local function build_col(gap: number, centre: number, dest: { number }): ()
		local total = gap * (SLAB_COUNT - 1)
		for i = 1, SLAB_COUNT do
			total += SLAB_H[i]
		end
		local top = centre + total * 0.5
		for k = 1, SLAB_COUNT do
			local idx = order[k]
			dest[idx] = top - SLAB_H[idx] * 0.5
			top -= SLAB_H[idx] + gap
		end
	end

	build_col(0.012, 0.0, SLAB_CY)
	build_col(0.2, (SLAB_EY[1] + SLAB_EY[10]) * 0.5, SLAB_SY)
end

-- ---- Shared math & formatting helpers ----

local function ease_smooth(x: number): number
	local c = math.clamp(x, 0.0, 1.0)
	return c * c * (3.0 - 2.0 * c)
end

local function slab_world_pos(idx1: number, explode: number): (number, number)
	local t = math.clamp(explode, 0.0, 1.0)
	local a = ease_smooth(t / 0.45)
	local u = math.clamp((t - 0.45) / 0.55, 0.0, 1.0)
	local bx = ease_smooth(u / 0.65)
	local by = ease_smooth((u - 0.20) / 0.80)
	local x = SLAB_EX[idx1] * bx
	local y0 = SLAB_CY[idx1] + (SLAB_SY[idx1] - SLAB_CY[idx1]) * a
	local y = y0 + (SLAB_EY[idx1] - y0) * by
	return x, y
end

local function fmt_val(v: number): string
	local av = math.abs(v)
	if av >= 100.0 then
		return string.format("%.1f", v)
	elseif av >= 10.0 then
		return string.format("%.2f", v)
	end
	return string.format("%.3f", v)
end

local function draw_viridis_bar(x: number, y: number, w: number, h: number): ()
	local steps = 24
	local seg_w = w / steps
	for i = 0, steps - 1 do
		local t = i / (steps - 1)
		local col = theme.colormap("viridis", t)
		local sx = x + i * seg_w
		local sw = if i == steps - 1 then (x + w) - sx else seg_w + 0.5
		scene.draw_rect_filled(sx, y, sw, h, col)
	end
	scene.draw_rect(x, y, w, h, COL_BORDER, 1.0)
end

-- ---- Preallocated module-local caches (minimal steady-state heap) ----

local last_seen_step = -1
local last_seen_latest = -1
local last_live_poll_frame = -1000
local settle_frames = 0
local last_hovered_written = -2

-- Cached slab_stats (18 x 6 = 108 numbers)
local cached_stats: { number } = table.create(SLAB_COUNT * 6, 0.0)
local has_stats = false

-- Cached evaluation metadata
local cached_eval = 0
local cached_inf_step = 0
local cached_timestep = 0
local cached_startup = false
local has_meta = false

-- Cached x0 preview tensor (128x128x4 RGBA -> 16,384 px == kImagePixelsMax, refreshed only on step change)
local cached_x0_tensor: TensorData? = nil
local has_x0 = false

-- Cached Viridis RGBA8 colors for the currently pinned or hovered slab tile
local cached_tile_slab = -1
local cached_tile_step = -1
local cached_tile_res = 0
local cached_tile_colors: { number } = table.create(MAX_TILE_CELLS, 0)
local has_tile = false

-- Cached top cross-attention prompt word weights (for 16x16 down2 / up1)
local cached_attn_slab = -1
local cached_attn_step = -1
local cached_attn_count = 0
local cached_attn_labels: { string } = table.create(8, "")
local cached_attn_weights: { number } = table.create(8, 0.0)

-- Preallocated label layout scratch tables
type LabelEntry = {
	idx0: number,
	ax: number,
	ay: number,
	y: number,
	w: number,
	x: number,
}
local left_entries: { LabelEntry } = {}
local right_entries: { LabelEntry } = {}
local label_hit_x: { number } = table.create(SLAB_COUNT, 0.0)
local label_hit_y: { number } = table.create(SLAB_COUNT, 0.0)
local label_hit_w: { number } = table.create(SLAB_COUNT, 0.0)
local label_hit_h: { number } = table.create(SLAB_COUNT, 0.0)

-- Preallocated gizmo scratch items
type GizmoItem = {
	name: string,
	dx: number,
	dy: number,
	depth: number,
	pos: boolean,
	ball: number,
	line: number,
	neg: number,
}
local gizmo_items: { GizmoItem } = {}
for k = 1, 6 do
	gizmo_items[k] = {
		name = "",
		dx = 0.0,
		dy = 0.0,
		depth = 0.0,
		pos = true,
		ball = 0,
		line = 0,
		neg = 0,
	}
end

local function refresh_step_caches(): ()
	local stats_t = sources.tensor("slab_stats")
	if stats_t ~= nil and #stats_t.values >= SLAB_COUNT * 6 then
		local vals = stats_t.values
		for i = 1, SLAB_COUNT * 6 do
			cached_stats[i] = vals[i] or 0.0
		end
		has_stats = true
	end

	local meta_t = sources.tensor("eval_meta")
	if meta_t ~= nil and #meta_t.values >= 4 then
		local mv = meta_t.values
		cached_eval = math.floor((mv[1] or 0.0) + 0.5)
		cached_inf_step = math.floor((mv[2] or 0.0) + 0.5)
		cached_timestep = math.floor((mv[3] or 0.0) + 0.5)
		cached_startup = (mv[4] or 0.0) > 0.5
		has_meta = true
	end

	local x0_t = sources.tensor("x0")
	if x0_t ~= nil and #x0_t.shape >= 2 then
		local h = x0_t.shape[1] or 0
		local w = x0_t.shape[2] or 0
		local ch = if #x0_t.shape >= 3 then (x0_t.shape[3] or 1) else 1
		if h >= 1 and w >= 1 and (h * w) <= 16384 and (ch == 3 or ch == 4) and #x0_t.values >= h * w * ch then
			cached_x0_tensor = x0_t
			has_x0 = true
		end
	end
end

local function refresh_tile_cache(slab_idx0: number, step_key: number): ()
	if slab_idx0 < 0 or slab_idx0 >= SLAB_COUNT then
		has_tile = false
		return
	end
	if has_tile and cached_tile_slab == slab_idx0 and cached_tile_step == step_key then
		return
	end
	local packed = sources.tensor("slabs_packed")
	if packed == nil then
		return
	end
	local vals = packed.values
	local idx1 = slab_idx0 + 1
	local res = SLAB_RES[idx1]
	local base = SLAB_OFFSETS[idx1]
	local count = res * res
	if #vals < base + count then
		return
	end
	local p1 = if has_stats then cached_stats[slab_idx0 * 6 + 1] else 0.0
	local p99 = if has_stats then cached_stats[slab_idx0 * 6 + 2] else 1.0
	local span = math.max(p99 - p1, 1e-6)
	for k = 1, count do
		local v = vals[base + k] or p1
		local t = math.clamp((v - p1) / span, 0.0, 1.0)
		cached_tile_colors[k] = theme.colormap("viridis", t)
	end
	cached_tile_slab = slab_idx0
	cached_tile_step = step_key
	cached_tile_res = res
	has_tile = true
end

local function refresh_attn_cache(slab_idx0: number, step_key: number): ()
	if slab_idx0 ~= 6 and slab_idx0 ~= 12 then
		cached_attn_count = 0
		return
	end
	if cached_attn_slab == slab_idx0 and cached_attn_step == step_key and cached_attn_count > 0 then
		return
	end
	local slot = if slab_idx0 == 6 then "attn_down2" else "attn_up1"
	local attn_t = sources.tensor(slot)
	if attn_t == nil then
		attn_t = sources.tensor("attn_mean")
	end
	if attn_t == nil or #attn_t.values < 256 then
		cached_attn_count = 0
		return
	end
	local vals = attn_t.values
	local n_tokens = math.floor(#vals / 256)
	local raw_scores: { { label: string, score: number } } = {}
	local total = 0.0

	if n_tokens >= 10 then
		for i = 1, #PROMPT_WORDS do
			local tok = PROMPT_TOKEN_IDX[i]
			if tok < n_tokens then
				local base = tok * 256
				local sum = 0.0
				for k = 1, 256 do
					sum += vals[base + k] or 0.0
				end
				local mean_v = sum / 256.0
				total += mean_v
				table.insert(raw_scores, { label = PROMPT_WORDS[i], score = mean_v })
			end
		end
	else
		local first_t = if n_tokens > 2 then 1 else 0
		local last_t = if n_tokens > 2 then n_tokens - 2 else n_tokens - 1
		for tok = first_t, last_t do
			local base = tok * 256
			local sum = 0.0
			for k = 1, 256 do
				sum += vals[base + k] or 0.0
			end
			local mean_v = sum / 256.0
			total += mean_v
			table.insert(raw_scores, { label = string.format("tok %d", tok), score = mean_v })
		end
	end

	table.sort(raw_scores, function(a: { label: string, score: number }, b: { label: string, score: number }): boolean
		return a.score > b.score
	end)

	local norm = if total > 1e-9 then 1.0 / total else 1.0
	local n_out = math.min(4, #raw_scores)
	for i = 1, n_out do
		cached_attn_labels[i] = raw_scores[i].label
		cached_attn_weights[i] = raw_scores[i].score * norm
	end
	cached_attn_count = n_out
	cached_attn_slab = slab_idx0
	cached_attn_step = step_key
end

-- ---- Top-right live XYZ orientation gizmo ----

local function draw_gizmo(vp_w: number): (number, number)
	local radius = 42.0
	local cx = vp_w - radius - 18.0
	local cy = radius + 16.0

	scene.draw_circle_filled(cx, cy, radius, COL_GZ_DISC)
	scene.draw_circle(cx, cy, radius, COL_GZ_RING, 1.0)

	-- Project unit triad from scene center using the live orbit camera.
	local ox, oy = scene.world_to_pixels(0.0, -1.7, 0.0)
	local xx, xy = scene.world_to_pixels(1.0, -1.7, 0.0)
	local yx, yy = scene.world_to_pixels(0.0, -0.7, 0.0)
	local zx, zy = scene.world_to_pixels(0.0, -1.7, 1.0)

	local vx_x, vx_y = xx - ox, xy - oy
	local vy_x, vy_y = yx - ox, yy - oy
	local vz_x, vz_y = zx - ox, zy - oy

	local max_len = math.max(
		math.sqrt(vx_x * vx_x + vx_y * vx_y),
		math.sqrt(vy_x * vy_x + vy_y * vy_y),
		math.sqrt(vz_x * vz_x + vz_y * vz_y),
		1e-3
	)
	local inv = 1.0 / max_len
	vx_x *= inv
	vx_y *= inv
	vy_x *= inv
	vy_y *= inv
	vz_x *= inv
	vz_y *= inv

	-- Right-handed 2D cross-product estimates axis camera-facing depth (+ toward viewer).
	local depth_x = -(vy_x * vz_y - vy_y * vz_x)
	local depth_y = -(vz_x * vx_y - vz_y * vx_x)
	local depth_z = -(vx_x * vy_y - vx_y * vy_x)

	local function set_item(k: number, name: string, dx: number, dy: number, d: number, pos: boolean, ball: number, line: number, neg: number): ()
		local it = gizmo_items[k]
		it.name = name
		it.dx = dx
		it.dy = dy
		it.depth = d
		it.pos = pos
		it.ball = ball
		it.line = line
		it.neg = neg
	end

	set_item(1, "X", vx_x, vx_y, depth_x, true, COL_GZ_X, COL_GZ_X_LINE, COL_GZ_X_NEG)
	set_item(2, "X", -vx_x, -vx_y, -depth_x, false, COL_GZ_X, COL_GZ_X_LINE, COL_GZ_X_NEG)
	set_item(3, "Y", vy_x, vy_y, depth_y, true, COL_GZ_Y, COL_GZ_Y_LINE, COL_GZ_Y_NEG)
	set_item(4, "Y", -vy_x, -vy_y, -depth_y, false, COL_GZ_Y, COL_GZ_Y_LINE, COL_GZ_Y_NEG)
	set_item(5, "Z", vz_x, vz_y, depth_z, true, COL_GZ_Z, COL_GZ_Z_LINE, COL_GZ_Z_NEG)
	set_item(6, "Z", -vz_x, -vz_y, -depth_z, false, COL_GZ_Z, COL_GZ_Z_LINE, COL_GZ_Z_NEG)

	table.sort(gizmo_items, function(a: GizmoItem, b: GizmoItem): boolean
		return a.depth < b.depth
	end)

	local arm_len = radius - 13.0
	local ball_r = 8.0
	local lh = ui.text_line_height()
	local drawn_tx: { number } = {}
	local drawn_ty: { number } = {}

	for k = 1, 6 do
		local it = gizmo_items[k]
		local px = cx + it.dx * arm_len
		local py = cy + it.dy * arm_len
		if it.pos then
			scene.draw_line(cx, cy, px, py, it.line, 1.5)
			scene.draw_circle_filled(px, py, ball_r, it.ball)
			local tw = ui.text_width(it.name, false)
			local tx = math.floor(px - tw * 0.5 + 0.5)
			local ty = math.floor(py - lh * 0.5 + 0.5)
			local overlaps = false
			for j = 1, #drawn_tx do
				if math.abs(tx - drawn_tx[j]) < 12.0 and math.abs(ty - drawn_ty[j]) < lh then
					overlaps = true
					break
				end
			end
			if not overlaps then
				scene.draw_text(tx, ty, it.name, COL_TEXT_BRIGHT, false)
				table.insert(drawn_tx, tx)
				table.insert(drawn_ty, ty)
			end
		else
			scene.draw_circle_filled(px, py, 4.5, COL_GZ_DISC)
			scene.draw_circle(px, py, 4.5, it.neg, 1.2)
		end
	end

	return cx - radius, cy + radius
end

-- ---- Bottom-right pinned/hovered slab readout card ----

local function readout_card_geometry(vp_w: number, vp_h: number, active_slab: number): (number, number, number, number)
	local card_w = 248.0
	local has_attn_rows = (active_slab == 6 or active_slab == 12) and cached_attn_count > 0
	local attn_h = if has_attn_rows then (26.0 + cached_attn_count * 18.0) else 0.0
	local card_h = 268.0 + attn_h
	local card_x = vp_w - card_w - 16.0
	local card_y = math.max(114.0, vp_h - card_h - 14.0)
	return card_x, card_y, card_w, card_h
end

local function draw_readout_card(vp_w: number, vp_h: number, active_slab: number, is_pinned: boolean): ()
	if active_slab < 0 or active_slab >= SLAB_COUNT then
		return
	end
	local idx1 = active_slab + 1
	local card_x, card_y, card_w, card_h = readout_card_geometry(vp_w, vp_h, active_slab)
	local pad = 12.0
	local inner_w = card_w - pad * 2.0
	local border_col = if is_pinned then COL_BRONZE else COL_BORDER

	scene.draw_rect_filled(card_x, card_y, card_w, card_h, COL_BG_CARD)
	scene.draw_rect(card_x, card_y, card_w, card_h, border_col, if is_pinned then 1.5 else 1.0)

	local cur_y = card_y + 10.0
	local title = SLAB_NAMES[idx1]
	local badge = if is_pinned then "PINNED" else "HOVER"
	local badge_w = ui.text_width(badge, true)
	scene.draw_text(card_x + pad, cur_y, title, if is_pinned then COL_BRONZE else COL_TEXT_BRIGHT, false)
	scene.draw_text(card_x + card_w - pad - badge_w, cur_y, badge, if is_pinned then COL_BRONZE else COL_TEXT_FAINT, true)
	cur_y += 18.0

	local res = SLAB_RES[idx1]
	local ch = SLAB_CH[idx1]
	local attn_n = SLAB_ATTN[idx1]
	local sub = if attn_n > 0
		then string.format("%d ch · %d×%d · %d× attn", ch, res, res, attn_n)
		else string.format("%d ch · %d×%d", ch, res, res)
	scene.draw_text(card_x + pad, cur_y, sub, COL_TEXT_MUTED, false)
	cur_y += 20.0

	-- Crisp res x res Viridis heatmap tile drawn via scene.draw_rect_filled cells.
	local tile_size = 128.0
	local tile_x = card_x + math.floor((card_w - tile_size) * 0.5)
	local tile_y = cur_y
	scene.draw_rect_filled(tile_x, tile_y, tile_size, tile_size, COL_BG_SUBTLE)
	if has_tile and cached_tile_slab == active_slab and cached_tile_res == res then
		local cell = tile_size / res
		local draw_sz = cell + 0.35
		for r = 0, res - 1 do
			local cy = tile_y + r * cell
			local row_base = r * res
			for c = 0, res - 1 do
				local col_u32 = cached_tile_colors[row_base + c + 1]
				scene.draw_rect_filled(tile_x + c * cell, cy, draw_sz, draw_sz, col_u32)
			end
		end
	else
		local msg = "Awaiting activations"
		local mw = ui.text_width(msg, false)
		scene.draw_text(tile_x + (tile_size - mw) * 0.5, tile_y + tile_size * 0.5 - 7.0, msg, COL_TEXT_FAINT, false)
	end
	scene.draw_rect(tile_x, tile_y, tile_size, tile_size, if is_pinned then COL_BRONZE_DIM else COL_BORDER, 1.0)
	cur_y = tile_y + tile_size + 10.0

	-- Viridis scale bar with p1 .. p99 endpoints.
	draw_viridis_bar(card_x + pad, cur_y, inner_w, 8.0)
	cur_y += 12.0

	local p1 = if has_stats then cached_stats[active_slab * 6 + 1] else 0.0
	local p99 = if has_stats then cached_stats[active_slab * 6 + 2] else 1.0
	local mean_v = if has_stats then cached_stats[active_slab * 6 + 3] else 0.0
	local std_v = if has_stats then cached_stats[active_slab * 6 + 4] else 0.0
	local max_v = if has_stats then cached_stats[active_slab * 6 + 5] else 0.0

	local p1_s = "p1 " .. fmt_val(p1)
	local p99_s = "p99 " .. fmt_val(p99)
	local p99_w = ui.text_width(p99_s, true)
	scene.draw_text(card_x + pad, cur_y, p1_s, COL_TEXT_MUTED, true)
	scene.draw_text(card_x + card_w - pad - p99_w, cur_y, p99_s, COL_TEXT_MUTED, true)
	cur_y += 18.0

	local stats_line = string.format("μ %s  σ %s  max %s", fmt_val(mean_v), fmt_val(std_v), fmt_val(max_v))
	scene.draw_text(card_x + pad, cur_y, stats_line, COL_TEXT_ATTN, true)
	cur_y += 18.0

	-- Cross-attention word weights when 16x16 cross-attention block (down2 / up1) is selected.
	if (active_slab == 6 or active_slab == 12) and cached_attn_count > 0 then
		scene.draw_line(card_x + pad, cur_y, card_x + card_w - pad, cur_y, COL_BORDER_SOFT, 1.0)
		cur_y += 6.0
		scene.draw_text(card_x + pad, cur_y, "Top prompt cross-attention", COL_TEXT_MUTED, false)
		cur_y += 18.0
		local bar_x = card_x + pad + 78.0
		local bar_w = inner_w - 118.0
		for i = 1, cached_attn_count do
			local word = cached_attn_labels[i]
			local wt = math.clamp(cached_attn_weights[i], 0.0, 1.0)
			local pct = string.format("%.2f", wt)
			local pct_w = ui.text_width(pct, true)
			scene.draw_text(card_x + pad, cur_y, word, COL_TEXT_ATTN, false)
			scene.draw_rect_filled(bar_x, cur_y + 4.0, bar_w, 6.0, COL_TRACK_BG)
			scene.draw_rect_filled(bar_x, cur_y + 4.0, math.max(2.0, bar_w * math.min(wt * 2.5, 1.0)), 6.0, COL_BRONZE)
			scene.draw_text(card_x + card_w - pad - pct_w, cur_y, pct, COL_TEXT_MUTED, true)
			cur_y += 18.0
		end
	end

	local hint = if is_pinned then "Click slab again to release" else "Click slab to pin readout"
	scene.draw_text(card_x + pad, cur_y + 2.0, hint, COL_TEXT_FAINT, false)
end

-- ---- Two-column de-overlapped knee-leader labels ----

local function draw_labels(
	vp_w: number,
	vp_h: number,
	explode: number,
	selected_slab: number,
	hovered_slab: number,
	gz_left: number,
	gz_bottom: number,
	has_card: boolean,
	card_left: number,
	card_top: number
): ()
	table.clear(left_entries)
	table.clear(right_entries)
	local mid_ax = 0.0
	local mid_ay = 0.0
	local has_mid_below = false
	local lh = ui.text_line_height()
	local gap = math.max(19.0, lh + 4.0)

	for i = 1, SLAB_COUNT do
		local idx0 = i - 1
		local cx, cy = slab_world_pos(i, explode)
		local hs = SLAB_S[i] * 0.5
		local hh = SLAB_H[i] * 0.5

		if SLAB_ARM[i] == "M" and explode >= 0.6 then
			local best_x, best_y = scene.world_to_pixels(cx - hs, cy - hh, -hs)
			local x2, y2 = scene.world_to_pixels(cx + hs, cy - hh, -hs)
			if y2 > best_y then
				best_x, best_y = x2, y2
			end
			local x3, y3 = scene.world_to_pixels(cx + hs, cy - hh, hs)
			if y3 > best_y then
				best_x, best_y = x3, y3
			end
			local x4, y4 = scene.world_to_pixels(cx - hs, cy - hh, hs)
			if y4 > best_y then
				best_x, best_y = x4, y4
			end
			mid_ax = best_x
			mid_ay = best_y
			has_mid_below = true
		else
			local is_left = cx < -0.4
			local p1x, p1y = scene.world_to_pixels(cx - hs, cy, -hs)
			local p2x, p2y = scene.world_to_pixels(cx + hs, cy, -hs)
			local p3x, p3y = scene.world_to_pixels(cx + hs, cy, hs)
			local p4x, p4y = scene.world_to_pixels(cx - hs, cy, hs)

			local bx, by = p1x, p1y
			if is_left then
				if p2x < bx then bx, by = p2x, p2y end
				if p3x < bx then bx, by = p3x, p3y end
				if p4x < bx then bx, by = p4x, p4y end
			else
				if p2x > bx then bx, by = p2x, p2y end
				if p3x > bx then bx, by = p3x, p3y end
				if p4x > bx then bx, by = p4x, p4y end
			end

			local tw = ui.text_width(SLAB_LABELS[i], false)
			local entry: LabelEntry = { idx0 = idx0, ax = bx, ay = by, y = by, w = tw, x = 0.0 }
			if is_left then
				table.insert(left_entries, entry)
			else
				table.insert(right_entries, entry)
			end
		end
	end

	local function layout_column(entries: { LabelEntry }, is_left: boolean): ()
		if #entries == 0 then
			return
		end
		table.sort(entries, function(a: LabelEntry, b: LabelEntry): boolean
			return a.ay < b.ay
		end)

		local ext_x = entries[1].ax
		local max_w = entries[1].w
		for k = 2, #entries do
			if is_left then
				if entries[k].ax < ext_x then ext_x = entries[k].ax end
			else
				if entries[k].ax > ext_x then ext_x = entries[k].ax end
			end
			if entries[k].w > max_w then
				max_w = entries[k].w
			end
		end

		local col_x = if is_left then (ext_x - 32.0) else (ext_x + 32.0)
		if is_left then
			local min_col_x = max_w + 18.0
			if col_x < min_col_x then
				col_x = min_col_x
			end
		else
			local max_right_edge = if has_card and (col_x + 8.0 + max_w > card_left - 12.0)
				then card_left - 12.0
				else vp_w - 14.0
			if col_x + 8.0 + max_w > max_right_edge then
				col_x = math.max(ext_x + 14.0, max_right_edge - max_w - 8.0)
			end
		end

		local top_limit = 34.0
		if not is_left and (col_x + 8.0 + max_w > gz_left - 10.0) then
			top_limit = math.max(top_limit, gz_bottom + 14.0)
		end

		local bot_limit = vp_h - lh - 10.0
		if not is_left and has_card and (col_x + 8.0 + max_w > card_left - 10.0) then
			bot_limit = math.min(bot_limit, card_top - lh - 12.0)
		end

		local prev_y = top_limit - gap
		for k = 1, #entries do
			local e = entries[k]
			e.y = math.max(e.ay, prev_y + gap)
			prev_y = e.y
		end

		local floor_y = bot_limit
		for k = #entries, 1, -1 do
			local e = entries[k]
			if e.y > floor_y then
				e.y = floor_y
			end
			floor_y = e.y - gap
		end

		for k = 1, #entries do
			local e = entries[k]
			local i1 = e.idx0 + 1
			local is_active = (e.idx0 == selected_slab) or (e.idx0 == hovered_slab)
			local text_col = if is_active
				then COL_BRONZE
				elseif SLAB_ATTN[i1] > 0 then COL_TEXT_ATTN
				else COL_TEXT_MUTED
			local line_col = if is_active then COL_BRONZE else COL_LEADER

			local tx = if is_left then (col_x - 8.0 - e.w) else (col_x + 8.0)
			tx = math.clamp(tx, 8.0, math.max(8.0, vp_w - e.w - 8.0))
			local ty = math.clamp(e.y - lh * 0.5, 4.0, math.max(4.0, vp_h - lh - 4.0))

			local start_x = if is_left then (e.ax - 4.0) else (e.ax + 4.0)
			local knee_x = if is_left then (col_x + 12.0) else (col_x - 12.0)
			local mid_y = ty + lh * 0.5
			scene.draw_line(start_x, e.ay, knee_x, mid_y, line_col, if is_active then 1.4 else 1.0)
			scene.draw_line(knee_x, mid_y, col_x, mid_y, line_col, if is_active then 1.4 else 1.0)
			scene.draw_text(tx, ty, SLAB_LABELS[i1], text_col, false)

			label_hit_x[i1] = tx - 3.0
			label_hit_y[i1] = ty - 2.0
			label_hit_w[i1] = e.w + 6.0
			label_hit_h[i1] = lh + 4.0
		end
	end

	layout_column(left_entries, true)
	layout_column(right_entries, false)

	if has_mid_below then
		local i1 = 10
		local is_active = (9 == selected_slab) or (9 == hovered_slab)
		local text_col = if is_active then COL_BRONZE else COL_TEXT_ATTN
		local tw = ui.text_width(SLAB_LABELS[i1], false)
		local tx = math.clamp(mid_ax - tw * 0.5, 8.0, math.max(8.0, vp_w - tw - 8.0))
		local ty = math.clamp(mid_ay + 12.0, 4.0, math.max(4.0, vp_h - lh - 6.0))
		scene.draw_line(mid_ax, mid_ay + 3.0, mid_ax, ty - 2.0, if is_active then COL_BRONZE else COL_LEADER, 1.0)
		scene.draw_text(tx, ty, SLAB_LABELS[i1], text_col, false)
		label_hit_x[i1] = tx - 3.0
		label_hit_y[i1] = ty - 2.0
		label_hit_w[i1] = tw + 6.0
		label_hit_h[i1] = lh + 4.0
	end
end

local function hit_test_label(mx: number, my: number): number
	for i = 1, SLAB_COUNT do
		local lx = label_hit_x[i]
		local ly = label_hit_y[i]
		local lw = label_hit_w[i]
		local lh = label_hit_h[i]
		if lw > 0.0 and mx >= lx and mx <= lx + lw and my >= ly and my <= ly + lh then
			return i - 1
		end
	end
	return -1
end

-- ---- Continuous evaluation scrub bar (canvas) ----

local function draw_scrub_canvas(w: number, h: number, cur: CursorInfo): ()
	local inp = canvas.begin("eval_scrub_canvas", w, h)
	local pad_x = 12.0
	local track_x = pad_x
	local track_w = math.max(40.0, w - pad_x * 2.0)
	local track_y = 44.0
	local track_h = 8.0

	canvas.rounded_rect_filled(0.0, 0.0, w, h, 4.0, COL_BG_SUBTLE)
	canvas.rounded_rect(0.0, 0.0, w, h, 4.0, COL_BORDER_SOFT, 1.0)

	local first_s = math.max(1, cur.first)
	local latest_s = math.max(first_s, cur.latest)
	local cur_s = if cur.step > 0 then cur.step else latest_s
	local eval_num = if has_meta and cached_eval > 0 then cached_eval else cur_s
	local inf_step = if has_meta and cached_inf_step > 0 then cached_inf_step else math.max(1, eval_num - 1)
	local t_val = if has_meta then cached_timestep else 0
	local startup_tag = if has_meta and cached_startup then "  ·  startup correction" else ""

	local header = string.format(
		"Evaluation %d / 51  ·  Step %d  ·  t = %d%s",
		eval_num,
		inf_step,
		t_val,
		startup_tag
	)
	canvas.text(pad_x, 12.0, header, COL_TEXT_BRIGHT, false)

	local mode_txt = if cur.live then "LIVE" else "SCRUB"
	local mode_col = if cur.live then COL_LIVE_TEAL else COL_BRONZE
	local mode_w = ui.text_width(mode_txt, true)
	canvas.text(w - pad_x - mode_w, 12.0, mode_txt, mode_col, true)

	local span = math.max(1, latest_s - first_s)
	local frac = math.clamp((cur_s - first_s) / span, 0.0, 1.0)

	-- Track background and bronze fill.
	canvas.rounded_rect_filled(track_x, track_y, track_w, track_h, 4.0, COL_TRACK_BG)
	canvas.rounded_rect_filled(track_x, track_y, math.max(6.0, track_w * frac), track_h, 4.0, COL_BRONZE)

	-- Tick marks along available evaluations.
	local tick_labels = { first_s, math.floor((first_s + latest_s) * 0.5), latest_s }
	for k = 1, #tick_labels do
		local tv = tick_labels[k]
		local tf = math.clamp((tv - first_s) / span, 0.0, 1.0)
		local tx = track_x + tf * track_w
		canvas.line(tx, track_y + track_h + 2.0, tx, track_y + track_h + 6.0, COL_BORDER, 1.0)
		local lbl = tostring(tv)
		local lw = ui.text_width(lbl, true)
		local lx = math.clamp(tx - lw * 0.5, pad_x, w - pad_x - lw)
		canvas.text(lx, track_y + track_h + 8.0, lbl, COL_TEXT_FAINT, true)
	end

	-- Playhead handle.
	local knob_x = track_x + frac * track_w
	local knob_y = track_y + track_h * 0.5
	canvas.circle_filled(knob_x, knob_y, 7.0, COL_TEXT_BRIGHT)
	canvas.circle(knob_x, knob_y, 7.0, COL_BRONZE, 2.0)

	-- Interactive continuous scrubbing on click or drag inside the scrub area.
	if cur.has_history and latest_s > first_s then
		local in_track = inp.y >= track_y - 16.0 and inp.y <= track_y + track_h + 18.0
		if (inp.clicked and in_track) or (inp.dragging and inp.active) then
			local drag_f = math.clamp((inp.x - track_x) / track_w, 0.0, 1.0)
			local target_step = math.floor(first_s + drag_f * (latest_s - first_s) + 0.5)
			if target_step ~= cur.step or cur.live then
				cursor.set(target_step)
			end
		end
	end

	canvas.finish()
end

-- ---- Main draw callback ----

return {
	draw = function(ctx: UiContext): ()
		local raw_sel = state.get("selected_slab")
		local selected_slab = if type(raw_sel) == "number"
			then math.clamp(math.floor(raw_sel + 0.5), -1, SLAB_COUNT - 1)
			else -1

		local raw_hov = state.get("hovered_slab")
		local hovered_slab = if type(raw_hov) == "number"
			then math.clamp(math.floor(raw_hov + 0.5), -1, SLAB_COUNT - 1)
			else -1

		local raw_exp = state.get("explode")
		local explode = if type(raw_exp) == "number" then math.clamp(raw_exp, 0.0, 1.0) else 1.0

		local cur = cursor.get()

		-- Detect run reset or step change and refresh cached tensors lazily.
		if cur.latest > 0 and last_seen_latest > 0 and cur.latest < last_seen_latest then
			has_stats = false
			has_meta = false
			has_x0 = false
			has_tile = false
			cached_attn_count = 0
			last_seen_step = -1
			settle_frames = 3
		end

		local step_key = if cur.step > 0 then cur.step else cur.latest
		if step_key ~= last_seen_step or cur.latest ~= last_seen_latest then
			last_seen_step = step_key
			last_seen_latest = cur.latest
			settle_frames = 2
		end

		local need_refresh = (not has_stats)
			or (not has_x0)
			or (settle_frames > 0)
			or (cur.live and (ctx.frame - last_live_poll_frame) >= 6)
		if need_refresh then
			if settle_frames > 0 then
				settle_frames -= 1
			end
			last_live_poll_frame = ctx.frame
			refresh_step_caches()
		end

		local avail_w, avail_h = ui.avail_size()
		local footer_h = 132.0
		local stage_w = math.max(320.0, avail_w)
		local stage_h = math.max(260.0, avail_h - footer_h - 8.0)

		-- Draw bottom docked strip first so button/slider edits flush to unet_slabs on the same frame
		-- and scene.finish() (which warms Metal PSOs on frame 1) executes at the end of draw().
		ui.set_cursor_pos(0.0, stage_h + 8.0)
		local x0_size = 124.0
		ui.group(function()
			local x0_img = cached_x0_tensor
			if has_x0 and x0_img ~= nil then
				ui.image("x0_preview", x0_img, {
					width = x0_size,
					height = x0_size,
					min = 0,
					max = 255,
					border = true,
				})
			else
				canvas.begin("x0_placeholder", x0_size, x0_size)
				canvas.rounded_rect_filled(0.0, 0.0, x0_size, x0_size, 3.0, COL_BG_SUBTLE)
				canvas.rounded_rect(0.0, 0.0, x0_size, x0_size, 3.0, COL_BORDER, 1.0)
				local msg = "Predicted x0"
				local mw = ui.text_width(msg, false)
				canvas.text((x0_size - mw) * 0.5, x0_size * 0.5 - 7.0, msg, COL_TEXT_FAINT, false)
				canvas.finish()
			end
		end)

		ui.same_line(0.0, 14.0)

		local right_w = math.max(260.0, stage_w - x0_size - 16.0)
		ui.group(function()
			draw_scrub_canvas(right_w, 84.0, cur)
			ui.spacing()
			local live_lbl = if cur.live then "Live" else "Go Live"
			if ui.button(live_lbl, 72.0, 26.0) then
				cursor.follow()
			end
			ui.same_line(0.0, 12.0)
			ui.set_next_width(140.0)
			local next_exp, exp_changed = ui.slider("Explode", explode, 0.0, 1.0, { format = "%.2f" })
			if exp_changed then
				explode = math.clamp(next_exp, 0.0, 1.0)
				state.set("explode", explode)
			end
			if selected_slab >= 0 then
				ui.same_line(0.0, 12.0)
				if ui.button("Clear Pin", 78.0, 26.0) then
					selected_slab = -1
					state.set("selected_slab", -1)
					picks.select({ clear = true })
				end
			end
			ui.same_line(0.0, 14.0)
			ui.text_muted("Bold frame: cross-attention · Bronze: selected · Drag to orbit")
		end)

		-- Refresh active slab readout caches after any Clear Pin click above.
		local active_slab = if selected_slab >= 0 then selected_slab else hovered_slab
		if active_slab >= 0 then
			refresh_tile_cache(active_slab, step_key)
			refresh_attn_cache(active_slab, step_key)
		end

		-- Primary 3-D U-Net viewport at top (azimuth 114 deg faces front-left +Z/-X matching site/unet.js -24 deg).
		ui.set_cursor_pos(0.0, 0.0)
		if scene.begin("unet_vp", stage_w, stage_h, {
			camera = "orbit",
			program = "unet_slabs",
			target = { 0.0, -1.70, 0.0 },
			distance = 15.8,
			azimuth = 114.0,
			elevation = 28.0,
			up = "y",
			axes = false,
			scale_bar = false,
		}) then
			scene.lines("unet_bounds", {
				xs = BOUNDS_XS,
				ys = BOUNDS_YS,
				zs = BOUNDS_ZS,
				color = theme.rgba(0, 0, 0, 0),
				width = 1.0,
			})

			scene.draw_text(16.0, 12.0, "Stable Diffusion 1.5 U-Net  ·  18 slabs  ·  12 skips", COL_TEXT_ATTN, false)

			local gz_left, gz_bottom = draw_gizmo(stage_w)

			local has_card = active_slab >= 0
			local card_x, card_y = 0.0, 0.0
			if has_card then
				card_x, card_y = readout_card_geometry(stage_w, stage_h, active_slab)
			end

			draw_labels(
				stage_w,
				stage_h,
				explode,
				selected_slab,
				hovered_slab,
				gz_left,
				gz_bottom,
				has_card,
				card_x,
				card_y
			)

			if has_card then
				draw_readout_card(stage_w, stage_h, active_slab, selected_slab >= 0)
			end

			local inp = scene.finish()

			-- Resolve hover from GPU pick or label hover.
			local next_hover = -1
			if inp.hover_pick ~= nil and inp.hover_pick.program == "unet_slabs" then
				local hidx = inp.hover_pick.index or inp.hover_pick.item
				if hidx ~= nil and hidx >= 0 and hidx < SLAB_COUNT then
					next_hover = math.floor(hidx + 0.5)
				end
			elseif inp.hovered then
				next_hover = hit_test_label(inp.x, inp.y)
			end

			if next_hover ~= last_hovered_written then
				last_hovered_written = next_hover
				state.set("hovered_slab", next_hover)
			end

			-- Resolve click toggle from GPU slab pick or label click.
			local clicked_slab = -1
			if inp.pick ~= nil and inp.pick.program == "unet_slabs" then
				local pidx = inp.pick.index or inp.pick.item
				if pidx ~= nil and pidx >= 0 and pidx < SLAB_COUNT then
					clicked_slab = math.floor(pidx + 0.5)
				end
			elseif inp.clicked then
				clicked_slab = hit_test_label(inp.x, inp.y)
			end

			if clicked_slab >= 0 then
				local next_sel = if clicked_slab == selected_slab then -1 else clicked_slab
				state.set("selected_slab", next_sel)
				if next_sel >= 0 then
					picks.select({ index = next_sel })
				else
					picks.select({ clear = true })
				end
			end
		end
	end,
}
