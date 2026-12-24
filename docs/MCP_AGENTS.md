# Using the studio from an AI agent (MCP)

The studio exposes 82 tools over the Model Context Protocol: create_character, character_view, make_portrait,
make_sprite, make_icon, animate_sprite, make_effect, make_texture, pack_spritesheet, adjust_image, export_assets,
storyboards, editing, repair and more. The MCP server is a thin client of the running studio and starts it if needed.
Point your MCP-capable agent at `studio_mcp.py` (source distribution) and call `help` first for the tool index.
