"""Style and modifier library. Fragments are kept short: SD-Turbo's CLIP window is ~75 tokens."""

CATEGORIES = ["Medium", "Genre", "Lighting", "Camera", "Mood", "Palette", "Detail"]

# (id, category, name, text)
_RAW = [
    # Medium
    ("anime", "Medium", "Anime", "anime style, cel-shaded, crisp line art, vibrant colors, expressive eyes"),
    ("painterly", "Medium", "Painterly", "digital painting, visible brush strokes, rich color, oil paint depth"),
    ("watercolor", "Medium", "Watercolor", "soft watercolor wash, bleeding edges, pastel palette, paper texture"),
    ("noir", "Medium", "Noir Comic", "noir comic ink, high contrast black and white, heavy cross-hatching"),
    ("photo", "Medium", "Photoreal", "photorealistic, 85mm lens, shallow depth of field, film grain, natural skin"),
    ("pixel", "Medium", "Pixel Art", "16-bit pixel art, crisp sprite edges, limited palette"),
    ("lowpoly", "Medium", "Low Poly", "low-poly 3D render, flat shading, geometric, soft gradients"),
    ("clay", "Medium", "Claymation", "claymation stop-motion, sculpted clay textures, handmade imperfections"),
    ("lineart", "Medium", "Line Art", "clean line art, minimal shading, smooth contours, monochrome"),
    ("ink", "Medium", "Ink Wash", "sumi-e ink wash painting, expressive brush, negative space"),
    ("3d", "Medium", "3D Render", "3d render, octane, subsurface scattering, studio lighting, high detail"),
    ("storybook", "Medium", "Storybook", "whimsical children's book illustration, soft colors, friendly shapes"),
    ("concept", "Medium", "Concept Art", "professional concept art, detailed environment design, matte painting"),
    ("poster", "Medium", "Retro Poster", "vintage travel poster, flat colors, bold shapes, screenprint texture"),
    # Genre
    ("cyberpunk", "Genre", "Cyberpunk", "cyberpunk, neon signage, holographic reflections, rain-slick streets"),
    ("fantasy", "Genre", "High Fantasy", "high fantasy, ornate armor, mythic atmosphere, volumetric god rays"),
    ("darkfantasy", "Genre", "Dark Fantasy", "dark fantasy, gothic horror, desaturated, heavy shadows"),
    ("steampunk", "Genre", "Steampunk", "steampunk, brass machinery, intricate gears, warm sepia tones"),
    ("scifi", "Genre", "Hard Sci-Fi", "hard sci-fi, clean mechanical design, reflective alloys, spaceship interior"),
    ("vaporwave", "Genre", "Vaporwave", "vaporwave, neon gradients, chrome, 80s nostalgia, grid horizon"),
    ("surreal", "Genre", "Surrealist", "surrealism, dream logic, impossible geometry, symbolic imagery"),
    ("western", "Genre", "Western", "wild west, dusty frontier, sun-bleached wood, long shadows"),
    ("postapoc", "Genre", "Post-apocalyptic", "post-apocalyptic, overgrown ruins, rusted metal, hazy light"),
    ("solarpunk", "Genre", "Solarpunk", "solarpunk, lush green architecture, bright optimistic future"),
    # Lighting
    ("golden", "Lighting", "Golden hour", "golden hour, warm backlight, long soft shadows"),
    ("rim", "Lighting", "Rim light", "strong rim lighting, glowing edges, dark background"),
    ("volumetric", "Lighting", "Volumetric rays", "volumetric light shafts, atmospheric haze"),
    ("neonlight", "Lighting", "Neon glow", "neon lighting, magenta and cyan glow, reflective wet surfaces"),
    ("soft", "Lighting", "Soft studio", "soft diffused studio lighting, gentle shadows"),
    ("candle", "Lighting", "Candlelight", "warm candlelight, flickering glow, deep shadows"),
    ("moon", "Lighting", "Moonlight", "cold moonlight, blue shadows, night atmosphere"),
    ("chiaroscuro", "Lighting", "Chiaroscuro", "dramatic chiaroscuro, single light source, deep contrast"),
    # Camera
    ("wide", "Camera", "Wide shot", "wide shot, environment dominates, small figure"),
    ("medium", "Camera", "Medium shot", "medium shot, waist up"),
    ("closeup", "Camera", "Close-up", "close-up portrait, detailed face, eyes in sharp focus"),
    ("macro", "Camera", "Macro", "macro photography, extreme detail, shallow focus"),
    ("low", "Camera", "Low angle", "low angle, heroic perspective, looking up"),
    ("top", "Camera", "Top-down", "top-down view, overhead perspective"),
    ("dutch", "Camera", "Dutch angle", "dutch angle, tilted horizon, tension"),
    ("bokeh", "Camera", "Bokeh", "creamy bokeh background, shallow depth of field"),
    ("fisheye", "Camera", "Fisheye", "fisheye lens, curved perspective, distorted edges"),
    # Mood
    ("serene", "Mood", "Serene", "serene, tranquil, peaceful atmosphere"),
    ("epic", "Mood", "Epic", "epic scale, awe-inspiring, dramatic atmosphere"),
    ("eerie", "Mood", "Eerie", "eerie, unsettling mood, fog, silence"),
    ("cozy", "Mood", "Cozy", "cozy, warm and inviting, soft textures"),
    ("melancholy", "Mood", "Melancholy", "melancholic, lonely, muted tones, rain"),
    ("joyful", "Mood", "Joyful", "joyful, playful, bright and energetic"),
    # Palette
    ("pastel", "Palette", "Pastel", "soft pastel color palette"),
    ("mono", "Palette", "Monochrome", "monochrome, single hue, tonal variations"),
    ("teal", "Palette", "Teal & orange", "teal and orange color grading, cinematic"),
    ("earth", "Palette", "Earth tones", "earth tone palette, ochre, umber, moss green"),
    ("jewel", "Palette", "Jewel tones", "rich jewel tones, emerald, sapphire, ruby"),
    ("bw", "Palette", "Black & white", "black and white, high contrast"),
    # Detail
    ("detailed", "Detail", "Highly detailed", "highly detailed, intricate, sharp focus"),
    ("minimal", "Detail", "Minimal", "minimalist composition, clean shapes, lots of negative space"),
    ("masterpiece", "Detail", "Masterpiece", "masterpiece, best quality, professional"),
    ("texture", "Detail", "Rich texture", "rich surface texture, tactile detail"),
    ("symmetry", "Detail", "Symmetry", "symmetrical composition, centered subject"),
]

STYLES = [{"id": i, "cat": c, "name": n, "text": t} for i, c, n, t in _RAW]

NEGATIVE_DEFAULT = (
    "blurry, deformed, extra limbs, bad anatomy, watermark, text, low quality, "
    "mutated hands, fused fingers, duplicate, cropped"
)

EXAMPLES = [
    "A confident young woman with auburn hair and a paint-stained denim jacket, coastal town behind her",
    "A battle-hardened knight in ornate armor standing in a misty forest",
    "A cyberpunk courier with neon goggles in a rain-slick alley, holographic tattoos",
    "A whimsical fox wearing a tiny vest, reading under a lantern",
    "An elderly scholar in a candlelit library, books floating around him",
    "A lighthouse keeper's cottage on a stormy cliff at dusk",
    "A {red|blue|golden} dragon curled around a ruined {castle|temple|lighthouse}",
    "A robot gardener tending glowing flowers in a greenhouse on Mars",
]
