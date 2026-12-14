--!strict

-- Stable Diffusion 1.5 Word Attribution (DAAM) 3-D stage UI piece.
-- Renders one single panel ("Word Attribution") answering:
-- "Where does each word of the prompt land in the image?"
-- Features interactive prompt word strip, flush vertical de-overlapped word rail
-- with continuous drag scrubbing across all 7 words (focus_word = 0.0..6.0),
-- live XYZ orientation gizmo, top-left focused word Jet readout card, and a
-- bottom continuous evaluation scrubber (1..51).

local WORD_COUNT = 7
local HALF_SIZE = 1.3
local STACK_BASE_Y = 0.42
local STACK_STEP_Y = 0.33
local FOCUS_LIFT_SELF = 0.14
local FOCUS_LIFT_ABOVE = 0.09

-- Semantic palette tokens are read from Sternbild's live `theme` roles inside draw callbacks.

-- Content words matching attribution.py / site/attribution-view.js.
local WORD_TEXT: { string } = {
	"a",
	"coral",
	"reef",
	"underwater",
	"photograph",
	"soft",
	"light",
}
local WORD_DEFAULT_TOKEN: { number } = { 1, 2, 3, 5, 6, 8, 9 }
local WORD_COMMA_AFTER: { boolean } = { false, false, true, false, true, false, false }

-- Invisible AABB lines so Orbit camera bounds cover plinth and lifted layers cleanly.
local BOUNDS_XS: { number } = { -1.8, 1.8 }
local BOUNDS_YS: { number } = { -0.2, 2.75 }
local BOUNDS_ZS: { number } = { -1.8, 1.8 }

-- ---- Shared math, color, and formatting helpers ----

local function fmt_val(v: number): string
	local av = math.abs(v)
	if av >= 100.0 then
		return string.format("%.1f", v)
	elseif av >= 10.0 then
		return string.format("%.2f", v)
	end
	return string.format("%.3f", v)
end

local function jet_u32(x: number): number
	local t = math.clamp(x, 0.0, 1.0)
	local r = math.clamp(math.min((t - 0.35) / 0.31, 1.0 - 0.5 * math.max(0.0, (t - 0.89) / 0.11)), 0.0, 1.0)
	local g = math.clamp(math.min((t - 0.125) / 0.25, (0.91 - t) / 0.27), 0.0, 1.0)
	local b = math.clamp(math.min(0.5 + 0.5 * (t / 0.11), (0.65 - t) / 0.31), 0.0, 1.0)
	return theme.rgba(
		math.floor(r * 255.0 + 0.5),
		math.floor(g * 255.0 + 0.5),
		math.floor(b * 255.0 + 0.5),
		255
	)
end

local function draw_scene_jet_bar(x: number, y: number, w: number, h: number): ()
	local steps = 24
	local seg_w = w / steps
	for i = 0, steps - 1 do
		local t = i / (steps - 1)
		local sx = x + i * seg_w
		local sw = if i == steps - 1 then (x + w) - sx else seg_w + 0.5
		scene.draw_rect_filled(sx, y, sw, h, jet_u32(t))
	end
	scene.draw_rect(x, y, w, h, theme.rule, 1.0)
end

local function draw_canvas_jet_bar(x: number, y: number, w: number, h: number): ()
	local steps = 20
	local seg_w = w / steps
	for i = 0, steps - 1 do
		local t = i / (steps - 1)
		local sx = x + i * seg_w
		local sw = if i == steps - 1 then (x + w) - sx else seg_w + 0.5
		canvas.rect_filled(sx, y, sw, h, jet_u32(t))
	end
	canvas.rect(x, y, w, h, theme.rule, 1.0)
end

local function focus_strength(focus_word: number, hovered_word: number): number
	if focus_word >= -0.5 then
		return 1.0
	end
	if hovered_word >= 0 and hovered_word < WORD_COUNT then
		return 0.90
	end
	return 0.0
end

local function word_weight(w0: number, focus_word: number, hovered_word: number): number
	if focus_word >= -0.5 then
		local fc = math.clamp(focus_word, 0.0, WORD_COUNT - 1)
		return math.clamp(1.0 - math.abs(w0 - fc), 0.0, 1.0)
	end
	if hovered_word == w0 then
		return 1.0
	end
	return 0.0
end

-- Exact layer Y elevation matching word_attribution_layers/1/draw.wgsl.
local function compute_layer_y(w0: number, focus_word: number, hovered_word: number): number
	local slot = (WORD_COUNT - 1) - w0
	local y = STACK_BASE_Y + slot * STACK_STEP_Y
	local fs = focus_strength(focus_word, hovered_word)
	if fs > 0.001 then
		for k = 0, WORD_COUNT - 1 do
			local wk = word_weight(k, focus_word, hovered_word)
			if wk > 0.001 then
				local k_slot = (WORD_COUNT - 1) - k
				if slot == k_slot then
					y += FOCUS_LIFT_SELF * wk * fs
				elseif slot > k_slot then
					y += FOCUS_LIFT_ABOVE * wk * fs
				end
			end
		end
	end
	return y
end

-- Piecewise-linear inverse mapping from pixel coordinate to continuous word index 0..6.
local function map_coord_to_word(coord: number, centers: { number }): number
	if coord <= centers[1] then
		return 0.0
	end
	if coord >= centers[WORD_COUNT] then
		return WORD_COUNT - 1.0
	end
	for i = 1, WORD_COUNT - 1 do
		local c0 = centers[i]
		local c1 = centers[i + 1]
		if coord >= c0 and coord <= c1 then
			local span = math.max(1e-3, c1 - c0)
			return (i - 1) + math.clamp((coord - c0) / span, 0.0, 1.0)
		end
	end
	return 0.0
end

local function focus_summary_label(focus_word: number): string
	if focus_word < -0.5 then
		return "All 7 words"
	end
	local fc = math.clamp(focus_word, 0.0, WORD_COUNT - 1.0)
	local lo = math.floor(fc)
	local hi = math.min(WORD_COUNT - 1, lo + 1)
	local frac = fc - lo
	if frac < 0.05 or lo == hi then
		return WORD_TEXT[lo + 1]
	elseif frac > 0.95 then
		return WORD_TEXT[hi + 1]
	end
	return string.format("%s → %s (%d%%)", WORD_TEXT[lo + 1], WORD_TEXT[hi + 1], math.floor(frac * 100.0 + 0.5))
end

-- ---- Module-local caches and preallocated scratch tables ----

local last_seen_step = -1
local last_seen_latest = -1
local last_live_poll_frame = -1000
local settle_frames = 0
local last_hovered_written = -2

-- Cached daam_ranges (7 x 3 = 21 numbers): [token_index, raw_min, raw_max]
local cached_ranges: { number } = table.create(WORD_COUNT * 3, 0.0)
local has_ranges = false

-- Cached evaluation metadata
local cached_eval = 0
local cached_inf_step = 0
local cached_timestep = 0
local cached_startup = false
local has_meta = false

-- Cached projected right-edge anchor coordinates and de-overlapped rail Y positions
local anchor_x: { number } = table.create(WORD_COUNT, 0.0)
local anchor_y: { number } = table.create(WORD_COUNT, 0.0)
local rail_y: { number } = { 132.0, 176.0, 220.0, 264.0, 308.0, 352.0, 396.0 }
local has_projected_rail = false

-- Prompt chip horizontal geometry scratch
local chip_x0: { number } = table.create(WORD_COUNT, 0.0)
local chip_x1: { number } = table.create(WORD_COUNT, 0.0)
local chip_cx: { number } = table.create(WORD_COUNT, 0.0)

-- Pointer gesture state for click vs continuous drag on prompt and rail
local prompt_was_down = false
local prompt_down_x = 0.0
local prompt_did_drag = false

local rail_was_down = false
local rail_down_y = 0.0
local rail_did_drag = false

-- Preallocated de-overlap scratch entries
type RailEntry = {
	w0: number,
	ay: number,
	y: number,
}
local rail_entries: { RailEntry } = {}
for k = 1, WORD_COUNT do
	rail_entries[k] = { w0 = k - 1, ay = 0.0, y = 0.0 }
end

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
	local ranges_t = sources.tensor("daam_ranges")
	if ranges_t ~= nil and #ranges_t.values >= WORD_COUNT * 3 then
		local vals = ranges_t.values
		for i = 1, WORD_COUNT * 3 do
			cached_ranges[i] = vals[i] or 0.0
		end
		has_ranges = true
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
end

local function set_focus_and_pick(next_focus: number): ()
	state.set("focus_word", next_focus)
	if next_focus >= -0.5 then
		local nearest = math.clamp(math.floor(next_focus + 0.5), 0, WORD_COUNT - 1)
		picks.select({ index = nearest })
	else
		picks.select({ clear = true })
	end
end

-- ---- Top interactive prompt strip (click to pin, horizontal drag to scrub words) ----

local function draw_prompt_strip(w: number, h: number, focus_word: number, hovered_word: number): (number, number)
	local inp = canvas.begin("prompt_strip", w, h)
	local col_bg_card = theme.with_alpha(theme.ground, 242)
	local col_bg_chip = theme.with_alpha(theme.plate, 225)
	local col_bg_chip_active = theme.with_alpha(theme.accent, 52)
	local col_border = theme.rule
	local col_border_soft = theme.rule_faint
	local col_bronze = theme.accent
	local col_text_bright = theme.text
	local col_text_attn = theme.with_alpha(theme.text, 230)
	local col_text_dim = theme.with_alpha(theme.secondary, 105)
	local col_text_faint = theme.faint
	local col_track_bg = theme.plate_hover

	canvas.rect_filled(0.0, 0.0, w, h, col_bg_card)
	canvas.line(0.0, h - 1.0, w, h - 1.0, col_border_soft, 1.0)

	local pad_x = 16.0
	local lh = ui.text_line_height()

	-- Line 1: Settled question subtitle.
	canvas.text(
		pad_x,
		7.0,
		"Where does each word of the prompt land in the image? · DAAM cumulative cross-attention",
		col_text_attn,
		false
	)

	-- Line 2: Clickable & continuously draggable prompt words.
	local row_y = 30.0
	local prefix = "Prompt:"
	canvas.text(pad_x, row_y, prefix, col_text_faint, false)
	local cur_x = pad_x + ui.text_width(prefix, false) + 10.0

	local chip_pad_x = 7.0
	local chip_h = lh + 6.0
	local chip_y = row_y - 3.0
	local fs = focus_strength(focus_word, hovered_word)
	local hover_word = -1

	for i = 1, WORD_COUNT do
		local w0 = i - 1
		local label = WORD_TEXT[i]
		local tw = ui.text_width(label, false)
		local cw = tw + chip_pad_x * 2.0
		chip_x0[i] = cur_x
		chip_x1[i] = cur_x + cw
		chip_cx[i] = cur_x + cw * 0.5

		if inp.hovered and inp.x >= chip_x0[i] and inp.x <= chip_x1[i] and inp.y >= chip_y - 2.0 and inp.y <= chip_y + chip_h + 2.0 then
			hover_word = w0
		end

		local wt = word_weight(w0, focus_word, hovered_word)
		local is_active = (fs > 0.2 and wt >= 0.35) or (hover_word == w0) or (hovered_word == w0)
		local is_dim = (focus_word >= -0.5) and (wt < 0.05) and (hover_word ~= w0)

		local bg_col = if is_active then col_bg_chip_active else col_bg_chip
		local border_col = if is_active then col_bronze elseif is_dim then col_border_soft else col_border
		local text_col = if is_active then col_bronze elseif is_dim then col_text_dim else col_text_bright

		canvas.rounded_rect_filled(cur_x, chip_y, cw, chip_h, 3.0, bg_col)
		canvas.rounded_rect(cur_x, chip_y, cw, chip_h, 3.0, border_col, if is_active then 1.3 else 1.0)
		canvas.text(cur_x + chip_pad_x, row_y, label, text_col, false)

		cur_x += cw
		if WORD_COMMA_AFTER[i] then
			canvas.text(cur_x + 2.0, row_y, ",", col_text_faint, false)
			cur_x += ui.text_width(",", false) + 7.0
		else
			cur_x += 6.0
		end
	end

	-- Continuous bronze scrub indicator gliding under the prompt words when focused.
	if focus_word >= -0.5 then
		local fc = math.clamp(focus_word, 0.0, WORD_COUNT - 1.0)
		local lo = math.floor(fc)
		local hi = math.min(WORD_COUNT - 1, lo + 1)
		local frac = fc - lo
		local ind_x = chip_cx[lo + 1] + (chip_cx[hi + 1] - chip_cx[lo + 1]) * frac
		canvas.line(chip_x0[1], chip_y + chip_h + 3.0, chip_x1[WORD_COUNT], chip_y + chip_h + 3.0, col_track_bg, 2.0)
		canvas.circle_filled(ind_x, chip_y + chip_h + 3.0, 3.5, col_bronze)
	end

	local next_focus = focus_word
	local in_row = inp.y >= chip_y - 6.0 and inp.y <= h and inp.x >= chip_x0[1] - 12.0 and inp.x <= chip_x1[WORD_COUNT] + 12.0
	if inp.down and inp.active then
		if not prompt_was_down then
			prompt_was_down = true
			prompt_down_x = inp.x
			prompt_did_drag = false
		elseif math.abs(inp.x - prompt_down_x) > 4.0 or inp.dragging then
			prompt_did_drag = true
			next_focus = map_coord_to_word(inp.x, chip_cx)
			set_focus_and_pick(next_focus)
		end
	else
		if inp.clicked and in_row and not prompt_did_drag then
			if hover_word >= 0 then
				local pinned_same = focus_word >= -0.5 and math.abs(focus_word - hover_word) < 0.05
				next_focus = if pinned_same then -1.0 else hover_word
				set_focus_and_pick(next_focus)
			end
		end
		prompt_was_down = false
		prompt_did_drag = false
	end

	canvas.finish()
	return next_focus, hover_word
end

-- ---- Flush right-side interactive word rail (click to pin, vertical drag to scrub) ----

local function draw_word_rail(w: number, h: number, focus_word: number, hovered_word: number): (number, number)
	local inp = canvas.begin("word_rail", w, h)
	local col_bronze = theme.accent
	local col_leader = theme.with_alpha(theme.rule, 230)
	local col_leader_dim = theme.with_alpha(theme.rule, 108)
	local col_text_bright = theme.text
	local col_text_attn = theme.with_alpha(theme.text, 230)
	local col_text_dim = theme.with_alpha(theme.secondary, 105)

	canvas.rect_filled(0.0, 0.0, w, h, theme.deep)
	local lh = ui.text_line_height()
	local track_x = 12.0
	local label_x = 24.0

	-- Subtle vertical scrub track spanning the 7 de-overlapped word slots.
	local top_y = rail_y[1]
	local bot_y = rail_y[WORD_COUNT]
	if bot_y > top_y + 4.0 then
		canvas.line(track_x, top_y, track_x, bot_y, theme.plate_hover, 2.0)
	end

	local fs = focus_strength(focus_word, hovered_word)
	local hover_word = -1

	for i = 1, WORD_COUNT do
		local w0 = i - 1
		local ry = rail_y[i]
		local ty = math.clamp(ry - lh * 0.5, 4.0, math.max(4.0, h - lh - 4.0))
		local tw = ui.text_width(WORD_TEXT[i], false)

		if inp.hovered and inp.x >= 0.0 and inp.x <= w and inp.y >= ty - 5.0 and inp.y <= ty + lh + 5.0 then
			hover_word = w0
		end

		local wt = word_weight(w0, focus_word, hovered_word)
		local is_active = (fs > 0.2 and wt >= 0.35) or (hover_word == w0) or (hovered_word == w0)
		local is_dim = (focus_word >= -0.5) and (wt < 0.05) and (hover_word ~= w0)

		local tick_col = if is_active then col_bronze elseif is_dim then col_leader_dim else col_leader
		local text_col = if is_active then col_bronze elseif is_dim then col_text_dim else col_text_attn

		-- Seamless horizontal leader continuation from scene right border (x = 0) into label.
		canvas.line(0.0, ry, track_x + 4.0, ry, tick_col, if is_active then 1.5 else 1.0)
		canvas.circle_filled(track_x, ry, if is_active then 3.2 else 2.2, tick_col)

		local clamped_x = math.min(label_x, math.max(16.0, w - tw - 6.0))
		canvas.text(clamped_x, ty, WORD_TEXT[i], text_col, false)
	end

	-- Gliding bronze scrub bead on the vertical rail during continuous focus drag.
	if focus_word >= -0.5 then
		local fc = math.clamp(focus_word, 0.0, WORD_COUNT - 1.0)
		local lo = math.floor(fc)
		local hi = math.min(WORD_COUNT - 1, lo + 1)
		local frac = fc - lo
		local bead_y = rail_y[lo + 1] + (rail_y[hi + 1] - rail_y[lo + 1]) * frac
		canvas.circle_filled(track_x, bead_y, 5.0, col_bronze)
		canvas.circle(track_x, bead_y, 5.0, col_text_bright, 1.2)
	end

	local next_focus = focus_word
	if inp.down and inp.active then
		if not rail_was_down then
			rail_was_down = true
			rail_down_y = inp.y
			rail_did_drag = false
		elseif math.abs(inp.y - rail_down_y) > 4.0 or inp.dragging then
			rail_did_drag = true
			next_focus = map_coord_to_word(inp.y, rail_y)
			set_focus_and_pick(next_focus)
		end
	else
		if inp.clicked and not rail_did_drag and hover_word >= 0 then
			local pinned_same = focus_word >= -0.5 and math.abs(focus_word - hover_word) < 0.05
			next_focus = if pinned_same then -1.0 else hover_word
			set_focus_and_pick(next_focus)
		end
		rail_was_down = false
		rail_did_drag = false
	end

	canvas.finish()
	return next_focus, hover_word
end

-- ---- Top-right live XYZ orientation gizmo (inside 3D scene) ----

local function draw_gizmo(vp_w: number): (number, number)
	local radius = 38.0
	local cx = vp_w - radius - 16.0
	local cy = radius + 14.0
	local col_gz_disc = theme.with_alpha(theme.plate, 228)
	local col_gz_ring = theme.rule
	local col_text_bright = theme.text
	local col_x_base = theme.series_color(4)
	local col_y_base = theme.series_color(2)
	local col_z_base = theme.series_color(1)
	local col_gz_x = theme.with_alpha(col_x_base, 220)
	local col_gz_x_line = col_x_base
	local col_gz_x_neg = theme.with_alpha(col_x_base, 125)
	local col_gz_y = col_y_base
	local col_gz_y_line = theme.with_alpha(col_y_base, 225)
	local col_gz_y_neg = theme.with_alpha(col_y_base, 120)
	local col_gz_z = col_z_base
	local col_gz_z_line = theme.with_alpha(col_z_base, 225)
	local col_gz_z_neg = theme.with_alpha(col_z_base, 120)

	scene.draw_circle_filled(cx, cy, radius, col_gz_disc)
	scene.draw_circle(cx, cy, radius, col_gz_ring, 1.0)

	local ox, oy = scene.world_to_pixels(0.0, 1.18, 0.0)
	local xx, xy = scene.world_to_pixels(1.0, 1.18, 0.0)
	local yx, yy = scene.world_to_pixels(0.0, 2.18, 0.0)
	local zx, zy = scene.world_to_pixels(0.0, 1.18, 1.0)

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

	set_item(1, "X", vx_x, vx_y, depth_x, true, col_gz_x, col_gz_x_line, col_gz_x_neg)
	set_item(2, "X", -vx_x, -vx_y, -depth_x, false, col_gz_x, col_gz_x_line, col_gz_x_neg)
	set_item(3, "Y", vy_x, vy_y, depth_y, true, col_gz_y, col_gz_y_line, col_gz_y_neg)
	set_item(4, "Y", -vy_x, -vy_y, -depth_y, false, col_gz_y, col_gz_y_line, col_gz_y_neg)
	set_item(5, "Z", vz_x, vz_y, depth_z, true, col_gz_z, col_gz_z_line, col_gz_z_neg)
	set_item(6, "Z", -vz_x, -vz_y, -depth_z, false, col_gz_z, col_gz_z_line, col_gz_z_neg)

	table.sort(gizmo_items, function(a: GizmoItem, b: GizmoItem): boolean
		return a.depth < b.depth
	end)

	local arm_len = radius - 12.0
	local ball_r = 7.5
	local lh = ui.text_line_height()
	local drawn_tx: { number } = {}
	local drawn_ty: { number } = {}

	for k = 1, 6 do
		local it = gizmo_items[k]
		local px = cx + it.dx * arm_len
		local py = cy + it.dy * arm_len
		if it.pos then
			scene.draw_line(cx, cy, px, py, it.line, 1.4)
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
				scene.draw_text(tx, ty, it.name, col_text_bright, false)
				table.insert(drawn_tx, tx)
				table.insert(drawn_ty, ty)
			end
		else
			scene.draw_circle_filled(px, py, 4.0, col_gz_disc)
			scene.draw_circle(px, py, 4.0, it.neg, 1.1)
		end
	end

	return cx - radius, cy + radius
end

-- ---- Top-left focused / hovered word readout card ----

local function draw_readout_card(focus_word: number, hovered_word: number): ()
	local is_pinned = focus_word >= -0.5
	local active_f = if is_pinned then math.clamp(focus_word, 0.0, WORD_COUNT - 1.0) else hovered_word
	if active_f < 0 then
		return
	end

	local lo = math.clamp(math.floor(active_f), 0, WORD_COUNT - 1)
	local hi = math.min(WORD_COUNT - 1, lo + 1)
	local frac = if is_pinned then (active_f - lo) else 0.0
	local is_blend = is_pinned and frac >= 0.05 and frac <= 0.95 and lo ~= hi
	local dom = math.clamp(math.floor(active_f + 0.5), 0, WORD_COUNT - 1)

	local tok_idx = if has_ranges
		then math.floor(cached_ranges[dom * 3 + 1] + 0.5)
		else WORD_DEFAULT_TOKEN[dom + 1]
	local raw_min = if has_ranges
		then cached_ranges[lo * 3 + 2] * (1.0 - frac) + cached_ranges[hi * 3 + 2] * frac
		else 0.0
	local raw_max = if has_ranges
		then cached_ranges[lo * 3 + 3] * (1.0 - frac) + cached_ranges[hi * 3 + 3] * frac
		else 1.0

	local title = if is_blend
		then string.format("%s → %s (%d%%)", WORD_TEXT[lo + 1], WORD_TEXT[hi + 1], math.floor(frac * 100.0 + 0.5))
		else string.format("%s · token %d", WORD_TEXT[dom + 1], tok_idx)
	local sub = "DAAM map · 64×64 bicubic"
	local min_s = fmt_val(raw_min)
	local max_s = fmt_val(raw_max)
	local hint = if is_pinned
		then "Click word again or All 7 Words to release"
		else "Click plane or word to pin"

	local pad = 12.0
	local max_tw = math.max(
		ui.text_width(title, false),
		ui.text_width(sub, false),
		ui.text_width(hint, false),
		ui.text_width(min_s, true) + ui.text_width(max_s, true) + 28.0
	)
	local card_w = math.max(236.0, math.ceil(max_tw + pad * 2.0 + 4.0))
	local card_h = 104.0
	local card_x = 16.0
	local card_y = 14.0
	local inner_w = card_w - pad * 2.0
	local border_col = if is_pinned then theme.accent else theme.rule

	scene.draw_rect_filled(card_x, card_y, card_w, card_h, theme.with_alpha(theme.ground, 242))
	scene.draw_rect(card_x, card_y, card_w, card_h, border_col, if is_pinned then 1.5 else 1.0)

	local cur_y = card_y + 10.0
	scene.draw_text(card_x + pad, cur_y, title, if is_pinned then theme.accent else theme.text, false)
	cur_y += 18.0

	scene.draw_text(card_x + pad, cur_y, sub, theme.secondary, false)
	cur_y += 20.0

	draw_scene_jet_bar(card_x + pad, cur_y, inner_w, 8.0)
	cur_y += 12.0

	local max_w = ui.text_width(max_s, true)
	scene.draw_text(card_x + pad, cur_y, min_s, theme.secondary, true)
	scene.draw_text(card_x + card_w - pad - max_w, cur_y, max_s, theme.secondary, true)
	cur_y += 18.0

	scene.draw_text(card_x + pad, cur_y, hint, theme.faint, false)
end

-- ---- Project 7 plane corners, compute de-overlapped rail Ys, and draw knee leaders ----

local function update_and_draw_leaders(
	vp_w: number,
	vp_h: number,
	focus_word: number,
	hovered_word: number,
	gz_bottom: number
): ()
	local lh = ui.text_line_height()
	local gap = math.max(24.0, lh + 9.0)

	for i = 1, WORD_COUNT do
		local w0 = i - 1
		local y = compute_layer_y(w0, focus_word, hovered_word)
		local p1x, p1y = scene.world_to_pixels(-HALF_SIZE, y, -HALF_SIZE)
		local p2x, p2y = scene.world_to_pixels(HALF_SIZE, y, -HALF_SIZE)
		local p3x, p3y = scene.world_to_pixels(HALF_SIZE, y, HALF_SIZE)
		local p4x, p4y = scene.world_to_pixels(-HALF_SIZE, y, HALF_SIZE)

		local bx, by = p1x, p1y
		if p2x > bx then bx, by = p2x, p2y end
		if p3x > bx then bx, by = p3x, p3y end
		if p4x > bx then bx, by = p4x, p4y end

		anchor_x[i] = bx
		anchor_y[i] = by
		local entry = rail_entries[i]
		entry.w0 = w0
		entry.ay = by
		entry.y = by
	end

	table.sort(rail_entries, function(a: RailEntry, b: RailEntry): boolean
		return a.ay < b.ay
	end)

	local top_bound = math.max(24.0, gz_bottom + 14.0)
	local bot_bound = math.max(top_bound + gap * (WORD_COUNT - 1), vp_h - 18.0)

	local prev_y = top_bound - gap
	for k = 1, WORD_COUNT do
		local e = rail_entries[k]
		e.y = math.max(e.ay, prev_y + gap)
		prev_y = e.y
	end

	local floor_y = bot_bound
	for k = WORD_COUNT, 1, -1 do
		local e = rail_entries[k]
		if e.y > floor_y then
			e.y = floor_y
		end
		floor_y = e.y - gap
	end

	if rail_entries[1].y < top_bound then
		local ceil_y = top_bound
		for k = 1, WORD_COUNT do
			local e = rail_entries[k]
			if e.y < ceil_y then
				e.y = ceil_y
			end
			ceil_y = e.y + gap
		end
	end

	local fs = focus_strength(focus_word, hovered_word)
	local col_bronze = theme.accent
	local col_leader = theme.with_alpha(theme.rule, 230)
	local col_leader_dim = theme.with_alpha(theme.rule, 108)
	for k = 1, WORD_COUNT do
		local e = rail_entries[k]
		local i1 = e.w0 + 1
		rail_y[i1] = e.y

		local wt = word_weight(e.w0, focus_word, hovered_word)
		local is_active = (fs > 0.2 and wt >= 0.35) or (hovered_word == e.w0)
		local is_dim = (focus_word >= -0.5) and (wt < 0.05) and (hovered_word ~= e.w0)
		local line_col = if is_active then col_bronze elseif is_dim then col_leader_dim else col_leader
		local line_w = if is_active then 1.5 else 1.0

		local ax = anchor_x[i1]
		local ay = anchor_y[i1]
		local start_x = math.min(ax + 4.0, vp_w - 8.0)
		local knee_x = math.clamp(vp_w - 22.0, start_x, vp_w)
		scene.draw_line(start_x, ay, knee_x, e.y, line_col, line_w)
		scene.draw_line(knee_x, e.y, vp_w, e.y, line_col, line_w)
	end
	has_projected_rail = true
end

-- ---- Bottom continuous evaluation scrub bar (canvas) ----

local function draw_scrub_canvas(w: number, h: number, cur: CursorInfo, focus_word: number): ()
	local inp = canvas.begin("eval_scrub_canvas", w, h)
	local pad_x = 14.0
	local track_x = pad_x
	local track_w = math.max(40.0, w - pad_x * 2.0)
	local track_y = 40.0
	local track_h = 8.0

	local col_bronze = theme.accent
	local col_text_bright = theme.text
	local col_border = theme.rule
	local col_text_faint = theme.faint

	canvas.rounded_rect_filled(0.0, 0.0, w, h, 4.0, theme.with_alpha(theme.plate, 235))
	canvas.rounded_rect(0.0, 0.0, w, h, 4.0, theme.rule_faint, 1.0)

	local first_s = math.max(1, cur.first)
	local latest_s = math.max(first_s, cur.latest)
	local cur_s = if cur.step > 0 then cur.step else latest_s
	local eval_num = if has_meta and cached_eval > 0 then cached_eval else cur_s
	local inf_step = if has_meta and cached_inf_step > 0 then cached_inf_step else math.max(1, eval_num - 1)
	local t_val = if has_meta then cached_timestep else 0
	local startup_tag = if has_meta and cached_startup then " · startup correction" else ""
	local word_tag = focus_summary_label(focus_word)

	local header = string.format(
		"Evaluation %d / 51  ·  Step %d  ·  t = %d%s  ·  Word: %s",
		eval_num,
		inf_step,
		t_val,
		startup_tag,
		word_tag
	)
	canvas.text(pad_x, 10.0, header, col_text_bright, false)

	local mode_txt = if cur.live then "LIVE" else "SCRUB"
	local mode_col = if cur.live then theme.series_color(2) else col_bronze
	local mode_w = ui.text_width(mode_txt, true)
	canvas.text(w - pad_x - mode_w, 10.0, mode_txt, mode_col, true)

	local span = math.max(1, latest_s - first_s)
	local frac = math.clamp((cur_s - first_s) / span, 0.0, 1.0)

	canvas.rounded_rect_filled(track_x, track_y, track_w, track_h, 4.0, theme.plate_hover)
	canvas.rounded_rect_filled(track_x, track_y, math.max(6.0, track_w * frac), track_h, 4.0, col_bronze)

	local mid_tick = math.floor((first_s + latest_s) * 0.5)
	local tick_labels = { first_s, mid_tick, latest_s }
	for k = 1, #tick_labels do
		local tv = tick_labels[k]
		local tf = math.clamp((tv - first_s) / span, 0.0, 1.0)
		local tx = track_x + tf * track_w
		canvas.line(tx, track_y + track_h + 2.0, tx, track_y + track_h + 6.0, col_border, 1.0)
		local lbl = tostring(tv)
		local lw = ui.text_width(lbl, true)
		local lx = math.clamp(tx - lw * 0.5, pad_x, w - pad_x - lw)
		canvas.text(lx, track_y + track_h + 7.0, lbl, col_text_faint, true)
	end

	local knob_x = track_x + frac * track_w
	local knob_y = track_y + track_h * 0.5
	canvas.circle_filled(knob_x, knob_y, 6.5, col_text_bright)
	canvas.circle(knob_x, knob_y, 6.5, col_bronze, 2.0)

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

local function draw_legend_strip(w: number, h: number): ()
	canvas.begin("jet_legend_strip", w, h)
	local lh = ui.text_line_height()
	local ty = math.max(2.0, (h - lh) * 0.5)
	local x = 0.0
	local low_lbl = "DAAM"
	canvas.text(x, ty, low_lbl, theme.secondary, false)
	x += ui.text_width(low_lbl, false) + 8.0

	local bar_w = 56.0
	local bar_h = 7.0
	draw_canvas_jet_bar(x, (h - bar_h) * 0.5, bar_w, bar_h)
	x += bar_w + 10.0

	local rest = "Low .. High (Jet) · Bronze: focused word · Drag prompt or word rail to scrub · Drag 3D to orbit"
	if x + ui.text_width(rest, false) <= w then
		canvas.text(x, ty, rest, theme.faint, false)
	else
		local short_rest = "Low .. High (Jet) · Bronze: focused word · Drag words to scrub"
		canvas.text(x, ty, short_rest, theme.faint, false)
	end
	canvas.finish()
end

-- ---- Main draw callback ----

return {
	draw = function(ctx: UiContext): ()
		local raw_focus = state.get("focus_word")
		local focus_word = if type(raw_focus) == "number"
			then math.clamp(raw_focus, -1.0, WORD_COUNT - 1.0)
			else -1.0

		local raw_hov = state.get("hovered_word")
		local hovered_word = if type(raw_hov) == "number"
			then math.clamp(math.floor(raw_hov + 0.5), -1, WORD_COUNT - 1)
			else -1

		local cur = cursor.get()

		if cur.latest > 0 and last_seen_latest > 0 and cur.latest < last_seen_latest then
			has_ranges = false
			has_meta = false
			last_seen_step = -1
			settle_frames = 3
		end

		local step_key = if cur.step > 0 then cur.step else cur.latest
		if step_key ~= last_seen_step or cur.latest ~= last_seen_latest then
			last_seen_step = step_key
			last_seen_latest = cur.latest
			settle_frames = 2
		end

		local need_refresh = (not has_ranges)
			or (not has_meta)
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
		local prompt_h = 58.0
		local footer_h = 112.0
		local rail_w = 216.0
		local stage_y = prompt_h + 4.0
		local stage_h = math.max(240.0, avail_h - prompt_h - footer_h - 12.0)
		local scene_w = math.max(320.0, avail_w - rail_w)

		-- Initialize sensible default vertical spacing before first 3D projection.
		if not has_projected_rail then
			local step_y = math.max(26.0, (stage_h - 160.0) / WORD_COUNT)
			for i = 1, WORD_COUNT do
				rail_y[i] = 112.0 + (i - 1) * step_y
			end
		end

		-- Draw 2D interactive strips first so state writes flush to word_attribution_layers
		-- on the exact same frame when scene.finish() executes at the end of draw().

		-- 1. Top interactive prompt bar.
		ui.set_cursor_pos(0.0, 0.0)
		local prompt_hover = -1
		focus_word, prompt_hover = draw_prompt_strip(avail_w, prompt_h, focus_word, hovered_word)

		-- 2. Flush right-side interactive word rail.
		ui.set_cursor_pos(scene_w, stage_y)
		local rail_hover = -1
		focus_word, rail_hover = draw_word_rail(rail_w, stage_h, focus_word, hovered_word)

		-- 3. Bottom docked continuous step scrubber + action buttons + Jet legend.
		local footer_y = stage_y + stage_h + 8.0
		ui.set_cursor_pos(0.0, footer_y)
		draw_scrub_canvas(avail_w, 76.0, cur, focus_word)

		ui.set_cursor_pos(0.0, footer_y + 82.0)
		local used_btn_w = 0.0
		if not cur.live then
			if ui.button("Follow Live", 96.0, 26.0) then
				cursor.follow()
			end
			used_btn_w = 96.0
		end
		if focus_word >= -0.5 then
			if used_btn_w > 0.0 then
				ui.same_line(0.0, theme.gap)
				used_btn_w += theme.gap
			end
			if ui.button("All 7 Words", 96.0, 26.0) then
				focus_word = -1.0
				set_focus_and_pick(-1.0)
			end
			used_btn_w += 96.0
		end
		if used_btn_w > 0.0 then
			ui.same_line(0.0, theme.pad)
			used_btn_w += theme.pad
		end
		local legend_w = math.max(180.0, avail_w - used_btn_w - 4.0)
		draw_legend_strip(legend_w, 26.0)

		-- 4. Primary 3-D Word Attribution viewport.
		ui.set_cursor_pos(0.0, stage_y)
		if scene.begin("attr_vp", scene_w, stage_h, {
			camera = "orbit",
			program = "word_attribution_layers",
			target = { 0.0, 1.22, 0.0 },
			distance = 6.0,
			azimuth = 118.0,
			elevation = 29.0,
			up = "y",
			axes = false,
			scale_bar = false,
		}) then
			scene.lines("attr_bounds", {
				xs = BOUNDS_XS,
				ys = BOUNDS_YS,
				zs = BOUNDS_ZS,
				color = theme.with_alpha(theme.deep, 0),
				width = 1.0,
			})

			local _, gz_bottom = draw_gizmo(scene_w)
			update_and_draw_leaders(scene_w, stage_h, focus_word, hovered_word, gz_bottom)
			draw_readout_card(focus_word, hovered_word)

			local inp = scene.finish()

			local ui_hover = if prompt_hover >= 0 then prompt_hover elseif rail_hover >= 0 then rail_hover else -1
			local next_hover = ui_hover
			if next_hover < 0 and inp.hover_pick ~= nil and inp.hover_pick.program == "word_attribution_layers" then
				local hidx = inp.hover_pick.index or inp.hover_pick.item
				if hidx ~= nil and hidx >= 0 and hidx < WORD_COUNT then
					next_hover = math.floor(hidx + 0.5)
				end
			end

			if next_hover ~= last_hovered_written then
				last_hovered_written = next_hover
				state.set("hovered_word", next_hover)
			end

			if inp.pick ~= nil and inp.pick.program == "word_attribution_layers" then
				local pidx = inp.pick.index or inp.pick.item
				if pidx ~= nil and pidx >= 0 and pidx < WORD_COUNT then
					local clicked_w = math.floor(pidx + 0.5)
					local pinned_same = focus_word >= -0.5 and math.abs(focus_word - clicked_w) < 0.05
					set_focus_and_pick(if pinned_same then -1.0 else clicked_w)
				end
			end
		end
	end,
}
