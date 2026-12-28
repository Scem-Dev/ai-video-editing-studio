"""48 palette-tokenized multi-layer starter SVG vector illustrations for the Shared Vector Vault ($0 local).

Every SVG uses semantic palette tokens (`#PRIMARY#`, `#SECONDARY#`, `#ACCENT#`, `#SURFACE#`, `#INK#`)
so one vector automatically harmonizes with all 40+ ColorHunt studio palettes and can be extruded to 3D.
"""
# ruff: noqa: E501

from __future__ import annotations

from typing import Any

STARTER_VECTORS: list[dict[str, Any]] = [
    {
        "id": "party_balloon",
        "name": "Party Balloon",
        "category": "celebration",
        "default_motion": "float_bob",
        "broad_themes": [
            "party", "birthday", "celebrate", "celebration", "happy", "fun", "joy", "kids", "family",
            "surprise", "launch", "milestone", "festival", "welcome", "decoration", "excited", "win",
            "janmadin", "khushi", "बर्थडे", "पार्टी", "जन्मदिन",
        ],
        "mood_vibes": ["celebration", "playful", "warm", "story_emotion"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M128 190 Q116 210 132 224 Q142 234 124 248" fill="none" stroke="#INK#" stroke-width="6"/>
  <ellipse cx="128" cy="102" rx="68" ry="82" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <ellipse cx="104" cy="74" rx="18" ry="28" fill="#SURFACE#" fill-opacity="0.45" transform="rotate(-18 104 74)"/>
  <circle cx="94" cy="52" r="8" fill="#SURFACE#" fill-opacity="0.8"/>
  <polygon points="116,184 140,184 128,198" fill="#ACCENT#" stroke="#INK#" stroke-width="6"/>
  <circle cx="192" cy="58" r="10" fill="#ACCENT#"/>
  <circle cx="56" cy="70" r="8" fill="#SECONDARY#"/>
</svg>""",
    },
    {
        "id": "cloud_fluffy",
        "name": "Fluffy Cloud",
        "category": "tech_ai",
        "default_motion": "float_bob",
        "broad_themes": [
            "cloud", "online", "digital", "ai", "dream", "sky", "weather", "travel", "freedom", "future",
            "storage", "sync", "remote", "internet", "soft", "peace", "calm", "imagine", "thinking", "vision",
        ],
        "mood_vibes": ["tech_future", "calm", "travel_lifestyle", "playful"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="88" cy="128" r="46" fill="#SURFACE#" stroke="#INK#" stroke-width="8"/>
  <circle cx="138" cy="106" r="56" fill="#SURFACE#" stroke="#INK#" stroke-width="8"/>
  <circle cx="182" cy="134" r="40" fill="#SURFACE#" stroke="#INK#" stroke-width="8"/>
  <rect x="76" y="128" width="112" height="46" rx="22" fill="#SURFACE#"/>
  <path d="M72 174 L190 174" stroke="#INK#" stroke-width="8"/>
  <path d="M88 152 Q128 136 168 152" fill="none" stroke="#SECONDARY#" stroke-width="9"/>
  <circle cx="138" cy="96" r="16" fill="#PRIMARY#" fill-opacity="0.35"/>
</svg>""",
    },
    {
        "id": "idea_bulb",
        "name": "Glowing Idea Bulb",
        "category": "idea_insight",
        "default_motion": "glow_pulse",
        "broad_themes": [
            "idea", "tip", "tips", "trick", "hack", "secret", "solution", "smart", "learn", "think",
            "insight", "advice", "clarity", "understand", "discovery", "explain", "brainstorm", "knowledge",
            "how", "why", "concept", "innovation", "strategy",
        ],
        "mood_vibes": ["idea_insight", "business_growth", "tech_future", "authority"],
        "svg": """<svg viewBox="0 0 256 256">
  <line x1="128" y1="16" x2="128" y2="38" stroke="#ACCENT#" stroke-width="9"/>
  <line x1="48" y1="48" x2="64" y2="64" stroke="#ACCENT#" stroke-width="9"/>
  <line x1="208" y1="48" x2="192" y2="64" stroke="#ACCENT#" stroke-width="9"/>
  <line x1="26" y1="116" x2="48" y2="116" stroke="#SECONDARY#" stroke-width="9"/>
  <line x1="208" y1="116" x2="230" y2="116" stroke="#SECONDARY#" stroke-width="9"/>
  <path d="M82 122 C82 78 174 78 174 122 C174 146 156 158 154 176 L102 176 C100 158 82 146 82 122 Z" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="114" cy="108" r="14" fill="#SURFACE#" fill-opacity="0.6"/>
  <path d="M114 152 L124 126 L132 142 L142 120" fill="none" stroke="#INK#" stroke-width="6"/>
  <rect x="102" y="178" width="52" height="18" rx="6" fill="#SECONDARY#" stroke="#INK#" stroke-width="7"/>
  <rect x="108" y="198" width="40" height="16" rx="6" fill="#SURFACE#" stroke="#INK#" stroke-width="7"/>
  <rect x="116" y="216" width="24" height="12" rx="6" fill="#INK#"/>
</svg>""",
    },
    {
        "id": "retro_telephone",
        "name": "Ringing Telephone",
        "category": "communication",
        "default_motion": "ring_wiggle",
        "broad_themes": [
            "phone", "telephone", "call", "contact", "talk", "support", "customer", "client", "booking",
            "enquiry", "reach", "connect", "helpline", "sales", "follow up", "ring", "speak", "ask",
            "service", "dealership", "showroom",
        ],
        "mood_vibes": ["communication", "business_growth", "urgent", "warm"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M46 106 C46 68 210 68 210 106 L216 124 C216 138 194 142 184 134 L172 114 C150 106 106 106 84 114 L72 134 C62 142 40 138 40 124 Z" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
  <path d="M62 154 C66 134 86 124 106 124 L150 124 C170 124 190 134 194 154 L208 212 C210 224 200 232 188 232 L68 232 C56 232 46 224 48 212 Z" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="128" cy="180" r="34" fill="#SURFACE#" stroke="#INK#" stroke-width="7"/>
  <circle cx="128" cy="180" r="14" fill="#SECONDARY#" stroke="#INK#" stroke-width="5"/>
  <path d="M66 44 Q128 18 190 44" fill="none" stroke="#SECONDARY#" stroke-width="8"/>
  <path d="M84 58 Q128 38 172 58" fill="none" stroke="#ACCENT#" stroke-width="6"/>
</svg>""",
    },
    {
        "id": "smartphone_ring",
        "name": "Smartphone Alert",
        "category": "communication",
        "default_motion": "ring_wiggle",
        "broad_themes": [
            "mobile", "smartphone", "app", "whatsapp", "message", "reel", "instagram", "youtube", "screen",
            "notification", "dm", "link", "bio", "download", "scroll", "camera", "android", "iphone",
        ],
        "mood_vibes": ["tech_future", "communication", "modern"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="70" y="24" width="116" height="208" rx="22" fill="#INK#" stroke="#INK#" stroke-width="6"/>
  <rect x="82" y="42" width="92" height="158" rx="10" fill="#SURFACE#"/>
  <rect x="94" y="60" width="68" height="28" rx="8" fill="#PRIMARY#"/>
  <rect x="94" y="100" width="68" height="16" rx="6" fill="#SECONDARY#"/>
  <rect x="94" y="126" width="48" height="16" rx="6" fill="#ACCENT#"/>
  <circle cx="128" cy="216" r="8" fill="#SURFACE#"/>
  <circle cx="188" cy="44" r="20" fill="#ACCENT#" stroke="#SURFACE#" stroke-width="6"/>
</svg>""",
    },
    {
        "id": "megaphone_alert",
        "name": "Megaphone Announcement",
        "category": "communication",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "announce", "marketing", "ad", "brand", "viral", "reach", "audience", "promote", "offer",
            "launch", "attention", "news", "update", "broadcast", "loud", "listen", "important", "hook",
        ],
        "mood_vibes": ["urgent", "business_growth", "hype"],
        "svg": """<svg viewBox="0 0 256 256">
  <polygon points="62,118 186,54 186,182 62,146" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <rect x="36" y="112" width="34" height="40" rx="10" fill="#SECONDARY#" stroke="#INK#" stroke-width="8"/>
  <path d="M74 150 L92 204 L118 198 L104 154 Z" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
  <line x1="204" y1="90" x2="230" y2="74" stroke="#ACCENT#" stroke-width="9"/>
  <line x1="206" y1="118" x2="236" y2="118" stroke="#SECONDARY#" stroke-width="9"/>
  <line x1="204" y1="146" x2="230" y2="162" stroke="#ACCENT#" stroke-width="9"/>
</svg>""",
    },
    {
        "id": "lightning_bolt",
        "name": "Power Lightning",
        "category": "energy_speed",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "fast", "speed", "instant", "power", "energy", "electric", "ev", "charge", "boost", "quick",
            "turbo", "action", "shock", "viral", "impact", "ai", "automation", "seconds", "effortless",
        ],
        "mood_vibes": ["hype", "tech_future", "urgent", "product_showcase"],
        "svg": """<svg viewBox="0 0 256 256">
  <polygon points="146,18 62,138 122,138 104,238 198,110 138,110" fill="#PRIMARY#" stroke="#INK#" stroke-width="9"/>
  <polygon points="140,46 88,124 126,124" fill="#SURFACE#" fill-opacity="0.45"/>
  <circle cx="192" cy="56" r="11" fill="#ACCENT#"/>
  <circle cx="62" cy="196" r="9" fill="#SECONDARY#"/>
</svg>""",
    },
    {
        "id": "rocket_launch",
        "name": "Growth Rocket",
        "category": "money_growth",
        "default_motion": "float_bob",
        "broad_themes": [
            "growth", "scale", "scaling", "startup", "launch", "success", "skyrocket", "upgrade", "next level",
            "future", "speed", "business", "revenue", "views", "reach", "boost", "ambition", "mission",
        ],
        "mood_vibes": ["business_growth", "hype", "tech_future"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M128 24 C166 56 176 112 170 166 L86 166 C80 112 90 56 128 24 Z" fill="#SURFACE#" stroke="#INK#" stroke-width="8"/>
  <path d="M104 54 C118 36 138 36 152 54 L158 76 L98 76 Z" fill="#ACCENT#" stroke="#INK#" stroke-width="6"/>
  <circle cx="128" cy="112" r="22" fill="#SECONDARY#" stroke="#INK#" stroke-width="7"/>
  <polygon points="86,130 48,176 86,166" fill="#PRIMARY#" stroke="#INK#" stroke-width="7"/>
  <polygon points="170,130 208,176 170,166" fill="#PRIMARY#" stroke="#INK#" stroke-width="7"/>
  <polygon points="104,172 152,172 128,234" fill="#ACCENT#" stroke="#INK#" stroke-width="7"/>
  <polygon points="116,174 140,174 128,212" fill="#PRIMARY#"/>
</svg>""",
    },
    {
        "id": "trophy_cup",
        "name": "Winner Trophy",
        "category": "money_growth",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "win", "winner", "best", "top", "award", "champion", "number one", "result", "achieve", "goal",
            "record", "proud", "excellence", "quality", "premium", "leader", "success", "victory",
        ],
        "mood_vibes": ["business_growth", "celebration", "authority", "hype"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M74 52 C40 52 38 112 78 118" fill="none" stroke="#PRIMARY#" stroke-width="14"/>
  <path d="M182 52 C216 52 218 112 178 118" fill="none" stroke="#PRIMARY#" stroke-width="14"/>
  <path d="M74 38 L182 38 L174 124 C170 156 150 174 128 174 C106 174 86 156 82 124 Z" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <rect x="116" y="174" width="24" height="28" fill="#SECONDARY#" stroke="#INK#" stroke-width="7"/>
  <rect x="82" y="202" width="92" height="24" rx="8" fill="#INK#"/>
  <polygon points="128,68 136,92 162,92 141,106 149,130 128,116 107,130 115,106 94,92 120,92" fill="#SURFACE#"/>
</svg>""",
    },
    {
        "id": "gift_box",
        "name": "Surprise Gift Box",
        "category": "celebration",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "gift", "present", "surprise", "bonus", "free", "offer", "reward", "birthday", "wedding",
            "festival", "special", "package", "delivery", "unboxing", "bundle", "treat",
        ],
        "mood_vibes": ["celebration", "warm", "playful", "product_showcase"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="52" y="106" width="152" height="118" rx="14" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <rect x="42" y="76" width="172" height="36" rx="10" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
  <rect x="114" y="76" width="28" height="148" fill="#SURFACE#" stroke="#INK#" stroke-width="6"/>
  <ellipse cx="102" cy="58" rx="28" ry="18" fill="#SECONDARY#" stroke="#INK#" stroke-width="7" transform="rotate(-22 102 58)"/>
  <ellipse cx="154" cy="58" rx="28" ry="18" fill="#SECONDARY#" stroke="#INK#" stroke-width="7" transform="rotate(22 154 58)"/>
  <circle cx="128" cy="68" r="12" fill="#SURFACE#" stroke="#INK#" stroke-width="6"/>
</svg>""",
    },
    {
        "id": "birthday_cake",
        "name": "Celebration Cake",
        "category": "celebration",
        "default_motion": "float_bob",
        "broad_themes": [
            "cake", "birthday", "candles", "party", "sweet", "celebration", "anniversary", "wish",
            "cutting", "midnight", "family", "dessert", "food", "केक", "जन्मदिन",
        ],
        "mood_vibes": ["celebration", "warm", "story_emotion"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="48" y="138" width="160" height="82" rx="16" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <path d="M48 158 Q74 176 96 158 Q128 178 160 158 Q182 176 208 158 L208 138 L48 138 Z" fill="#SURFACE#" stroke="#INK#" stroke-width="6"/>
  <rect x="76" y="96" width="104" height="44" rx="12" fill="#SECONDARY#" stroke="#INK#" stroke-width="7"/>
  <rect x="120" y="58" width="16" height="38" rx="5" fill="#SURFACE#" stroke="#INK#" stroke-width="6"/>
  <path d="M128 24 C142 38 142 54 128 58 C114 54 114 38 128 24 Z" fill="#ACCENT#" stroke="#INK#" stroke-width="5"/>
</svg>""",
    },
    {
        "id": "heart_spark",
        "name": "Glowing Heart",
        "category": "story_emotion",
        "default_motion": "glow_pulse",
        "broad_themes": [
            "love", "family", "care", "heart", "health", "happy", "mom", "dad", "baby", "feel",
            "favorite", "passion", "thank", "grateful", "trust", "bond", "emotion", "smile",
        ],
        "mood_vibes": ["story_emotion", "warm", "celebration"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M128 220 C128 220 34 156 34 94 C34 56 64 34 96 34 C114 34 124 44 128 54 C132 44 142 34 160 34 C192 34 222 56 222 94 C222 156 128 220 128 220 Z" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
  <ellipse cx="86" cy="84" rx="16" ry="24" fill="#SURFACE#" fill-opacity="0.45" transform="rotate(-30 86 84)"/>
  <circle cx="204" cy="46" r="10" fill="#PRIMARY#"/>
  <circle cx="52" cy="186" r="8" fill="#SECONDARY#"/>
</svg>""",
    },
    {
        "id": "rupee_coin",
        "name": "Money & Profit Coin",
        "category": "money_growth",
        "default_motion": "tilt_3d",
        "broad_themes": [
            "money", "price", "cost", "budget", "profit", "revenue", "salary", "income", "save", "savings",
            "investment", "finance", "lakh", "crore", "rupee", "discount", "affordable", "value", "roi",
            "पैसा", "पैसे", "मुनाफा", "बजट",
        ],
        "mood_vibes": ["business_growth", "authority", "product_showcase"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="128" cy="128" r="96" fill="#PRIMARY#" stroke="#INK#" stroke-width="9"/>
  <circle cx="128" cy="128" r="74" fill="#SECONDARY#" fill-opacity="0.25" stroke="#SURFACE#" stroke-width="6"/>
  <line x1="92" y1="86" x2="164" y2="86" stroke="#INK#" stroke-width="12"/>
  <line x1="92" y1="112" x2="164" y2="112" stroke="#INK#" stroke-width="10"/>
  <path d="M104 86 C144 86 144 134 100 134 L156 184" fill="none" stroke="#INK#" stroke-width="12"/>
</svg>""",
    },
    {
        "id": "growth_chart",
        "name": "Rising Growth Chart",
        "category": "money_growth",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "chart", "data", "stats", "growth", "increase", "sales", "analytics", "performance", "metrics",
            "results", "report", "market", "trend", "compare", "business", "demand", "roi",
        ],
        "mood_vibes": ["business_growth", "authority", "tech_future"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="44" y="148" width="36" height="68" rx="8" fill="#SECONDARY#" stroke="#INK#" stroke-width="7"/>
  <rect x="104" y="114" width="36" height="102" rx="8" fill="#PRIMARY#" stroke="#INK#" stroke-width="7"/>
  <rect x="164" y="68" width="36" height="148" rx="8" fill="#ACCENT#" stroke="#INK#" stroke-width="7"/>
  <path d="M48 112 L114 78 L184 36" fill="none" stroke="#INK#" stroke-width="9"/>
  <polygon points="196,28 164,32 184,56" fill="#INK#"/>
</svg>""",
    },
    {
        "id": "ev_scooter",
        "name": "EV Scooter",
        "category": "mobility_auto",
        "default_motion": "slide_peek",
        "broad_themes": [
            "scooter", "ev", "electric", "two-wheeler", "bike", "ride", "commute", "mileage", "range",
            "battery", "motor", "showroom", "expo", "dealer", "vehicle", "wheels", "स्कूटर", "गाड़ी",
        ],
        "mood_vibes": ["product_showcase", "modern", "tech_future"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="72" cy="184" r="32" fill="#INK#"/>
  <circle cx="72" cy="184" r="14" fill="#SURFACE#"/>
  <circle cx="192" cy="184" r="32" fill="#INK#"/>
  <circle cx="192" cy="184" r="14" fill="#SURFACE#"/>
  <path d="M52 152 L118 152 L148 180 L190 180 L170 84 L196 76" fill="none" stroke="#INK#" stroke-width="10"/>
  <path d="M56 144 C64 114 118 114 128 144 L144 172 L56 172 Z" fill="#PRIMARY#" stroke="#INK#" stroke-width="7"/>
  <path d="M160 88 L194 146 L168 156 L150 96 Z" fill="#SECONDARY#" stroke="#INK#" stroke-width="7"/>
  <rect x="74" y="106" width="54" height="18" rx="8" fill="#ACCENT#" stroke="#INK#" stroke-width="6"/>
  <circle cx="196" cy="108" r="10" fill="#PRIMARY#" stroke="#INK#" stroke-width="5"/>
</svg>""",
    },
    {
        "id": "electric_car",
        "name": "Modern EV Car",
        "category": "mobility_auto",
        "default_motion": "slide_peek",
        "broad_themes": [
            "car", "suv", "auto", "vehicle", "drive", "test drive", "vinfast", "skandaa", "dealership",
            "showroom", "luxury", "adas", "road", "trip", "dashboard", "engine", "कार", "शोरूम",
        ],
        "mood_vibes": ["product_showcase", "authority", "modern"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M36 148 L58 96 C66 82 80 76 96 76 L160 76 C176 76 190 82 198 96 L220 148 L226 178 C226 188 218 194 208 194 L48 194 C38 194 30 188 30 178 Z" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <path d="M72 134 L86 96 L170 96 L184 134 Z" fill="#SECONDARY#" stroke="#INK#" stroke-width="6"/>
  <circle cx="76" cy="194" r="24" fill="#INK#"/>
  <circle cx="76" cy="194" r="10" fill="#SURFACE#"/>
  <circle cx="180" cy="194" r="24" fill="#INK#"/>
  <circle cx="180" cy="194" r="10" fill="#SURFACE#"/>
  <rect x="44" y="152" width="24" height="14" rx="5" fill="#SURFACE#"/>
  <rect x="188" y="152" width="24" height="14" rx="5" fill="#ACCENT#"/>
</svg>""",
    },
    {
        "id": "battery_charge",
        "name": "Power Battery",
        "category": "mobility_auto",
        "default_motion": "glow_pulse",
        "broad_themes": [
            "battery", "charge", "charging", "range", "long life", "backup", "power", "ev", "energy",
            "full", "mileage", "endurance", "stamina", "बैटरी",
        ],
        "mood_vibes": ["product_showcase", "tech_future", "hype"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="70" y="48" width="116" height="184" rx="18" fill="#SURFACE#" stroke="#INK#" stroke-width="9"/>
  <rect x="102" y="24" width="52" height="24" rx="6" fill="#INK#"/>
  <rect x="86" y="168" width="84" height="46" rx="8" fill="#PRIMARY#"/>
  <rect x="86" y="114" width="84" height="44" rx="8" fill="#SECONDARY#"/>
  <polygon points="138,66 106,124 128,124 120,174 156,112 132,112" fill="#ACCENT#" stroke="#INK#" stroke-width="5"/>
</svg>""",
    },
    {
        "id": "shield_trust",
        "name": "Trust Shield",
        "category": "trust_authority",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "trust", "safe", "safety", "warranty", "guarantee", "secure", "verified", "official",
            "protection", "quality", "reliable", "certified", "genuine", "brand", "promise",
        ],
        "mood_vibes": ["authority", "business_growth", "product_showcase"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M128 24 L208 58 L208 128 C208 182 172 216 128 234 C84 216 48 182 48 128 L48 58 Z" fill="#SECONDARY#" stroke="#INK#" stroke-width="9"/>
  <path d="M128 44 L188 70 L188 126 C188 168 160 196 128 212 Z" fill="#PRIMARY#" fill-opacity="0.35"/>
  <path d="M90 130 L118 158 L170 98" fill="none" stroke="#SURFACE#" stroke-width="16"/>
</svg>""",
    },
    {
        "id": "stopwatch_timer",
        "name": "Speed Stopwatch",
        "category": "time_urgency",
        "default_motion": "pendulum_swing",
        "broad_themes": [
            "time", "minutes", "seconds", "fast", "quick", "save time", "deadline", "hours", "daily",
            "routine", "schedule", "wait", "instant", "now", "today", "limited", "urgency",
        ],
        "mood_vibes": ["urgent", "business_growth", "hype"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="106" y="22" width="44" height="18" rx="6" fill="#INK#"/>
  <line x1="128" y1="40" x2="128" y2="56" stroke="#INK#" stroke-width="10"/>
  <line x1="186" y1="68" x2="202" y2="54" stroke="#ACCENT#" stroke-width="12"/>
  <circle cx="128" cy="140" r="84" fill="#SURFACE#" stroke="#INK#" stroke-width="9"/>
  <circle cx="128" cy="140" r="64" fill="#PRIMARY#" fill-opacity="0.22"/>
  <line x1="128" y1="140" x2="128" y2="94" stroke="#INK#" stroke-width="10"/>
  <line x1="128" y1="140" x2="164" y2="140" stroke="#ACCENT#" stroke-width="9"/>
  <circle cx="128" cy="140" r="10" fill="#INK#"/>
</svg>""",
    },
    {
        "id": "brain_ai",
        "name": "Smart AI Brain",
        "category": "tech_ai",
        "default_motion": "glow_pulse",
        "broad_themes": [
            "ai", "artificial intelligence", "smart", "mind", "brain", "algorithm", "automation",
            "thinking", "logic", "model", "prompt", "editing", "intelligent", "learn", "strategy",
        ],
        "mood_vibes": ["tech_future", "idea_insight", "modern"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="96" cy="96" r="42" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="160" cy="96" r="42" fill="#SECONDARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="88" cy="150" r="38" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="168" cy="150" r="38" fill="#SECONDARY#" stroke="#INK#" stroke-width="8"/>
  <line x1="128" y1="54" x2="128" y2="196" stroke="#INK#" stroke-width="8"/>
  <circle cx="96" cy="112" r="10" fill="#SURFACE#"/>
  <circle cx="160" cy="112" r="10" fill="#SURFACE#"/>
  <circle cx="128" cy="144" r="14" fill="#ACCENT#" stroke="#INK#" stroke-width="6"/>
</svg>""",
    },
    {
        "id": "gears_system",
        "name": "System Gears",
        "category": "tech_ai",
        "default_motion": "orbit_drift",
        "broad_themes": [
            "system", "process", "workflow", "setup", "engine", "mechanism", "automation", "build",
            "steps", "settings", "operation", "pipeline", "works", "engineering", "factory",
        ],
        "mood_vibes": ["tech_future", "business_growth", "authority"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="104" cy="140" r="56" fill="#PRIMARY#" stroke="#INK#" stroke-width="9"/>
  <circle cx="104" cy="140" r="24" fill="#SURFACE#" stroke="#INK#" stroke-width="7"/>
  <rect x="94" y="68" width="20" height="20" rx="4" fill="#PRIMARY#" stroke="#INK#" stroke-width="6"/>
  <rect x="94" y="192" width="20" height="20" rx="4" fill="#PRIMARY#" stroke="#INK#" stroke-width="6"/>
  <rect x="32" y="130" width="20" height="20" rx="4" fill="#PRIMARY#" stroke="#INK#" stroke-width="6"/>
  <circle cx="176" cy="86" r="38" fill="#SECONDARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="176" cy="86" r="16" fill="#SURFACE#" stroke="#INK#" stroke-width="6"/>
  <circle cx="176" cy="186" r="26" fill="#ACCENT#" stroke="#INK#" stroke-width="7"/>
</svg>""",
    },
    {
        "id": "compass_guide",
        "name": "Direction Compass",
        "category": "travel_lifestyle",
        "default_motion": "pendulum_swing",
        "broad_themes": [
            "guide", "direction", "explore", "journey", "roadmap", "travel", "place", "destination",
            "discover", "choose", "decision", "path", "navigate", "right way", "find",
        ],
        "mood_vibes": ["travel_lifestyle", "idea_insight", "authority"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="128" cy="128" r="94" fill="#SURFACE#" stroke="#INK#" stroke-width="9"/>
  <circle cx="128" cy="128" r="76" fill="#SECONDARY#" fill-opacity="0.20" stroke="#INK#" stroke-width="5"/>
  <polygon points="128,54 152,128 128,144 104,128" fill="#ACCENT#" stroke="#INK#" stroke-width="6"/>
  <polygon points="128,202 152,128 128,112 104,128" fill="#PRIMARY#" stroke="#INK#" stroke-width="6"/>
  <circle cx="128" cy="128" r="12" fill="#SURFACE#" stroke="#INK#" stroke-width="6"/>
</svg>""",
    },
    {
        "id": "location_pin",
        "name": "Map Location Pin",
        "category": "travel_lifestyle",
        "default_motion": "bounce_drop",
        "broad_themes": [
            "location", "place", "city", "visit", "delhi", "coimbatore", "munnar", "india", "showroom",
            "expo", "venue", "address", "near", "map", "spot", "destination", "travel", "here",
        ],
        "mood_vibes": ["travel_lifestyle", "product_showcase", "warm"],
        "svg": """<svg viewBox="0 0 256 256">
  <ellipse cx="128" cy="224" rx="46" ry="12" fill="#INK#" fill-opacity="0.28"/>
  <path d="M128 28 C80 28 48 62 48 106 C48 160 128 220 128 220 C128 220 208 160 208 106 C208 62 176 28 128 28 Z" fill="#ACCENT#" stroke="#INK#" stroke-width="9"/>
  <circle cx="128" cy="104" r="32" fill="#SURFACE#" stroke="#INK#" stroke-width="7"/>
  <circle cx="128" cy="104" r="14" fill="#PRIMARY#"/>
</svg>""",
    },
    {
        "id": "mountain_sun",
        "name": "Mountain & Sun",
        "category": "travel_lifestyle",
        "default_motion": "float_bob",
        "broad_themes": [
            "mountain", "hill", "nature", "vacation", "trip", "ooty", "kodaikanal", "munnar", "scenic",
            "morning", "view", "outdoor", "peaceful", "weekend", "escape", "village", "adventure",
        ],
        "mood_vibes": ["travel_lifestyle", "calm", "story_emotion"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="182" cy="72" r="30" fill="#PRIMARY#" stroke="#INK#" stroke-width="7"/>
  <polygon points="24,208 104,76 184,208" fill="#SECONDARY#" stroke="#INK#" stroke-width="8"/>
  <polygon points="104,76 130,118 104,108 78,118" fill="#SURFACE#"/>
  <polygon points="108,208 176,104 234,208" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
</svg>""",
    },
    {
        "id": "airplane_travel",
        "name": "Travel Airplane",
        "category": "travel_lifestyle",
        "default_motion": "slide_peek",
        "broad_themes": [
            "flight", "travel", "airport", "trip", "journey", "abroad", "international", "embassy",
            "visa", "global", "world", "holiday", "tour", "fly", "export",
        ],
        "mood_vibes": ["travel_lifestyle", "business_growth", "modern"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M214 44 C198 38 174 52 152 74 L60 66 L44 82 L114 112 L78 148 L48 144 L36 156 L72 176 L92 212 L104 200 L100 170 L136 134 L166 204 L182 188 L174 96 C196 74 220 56 214 44 Z" fill="#SECONDARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="166" cy="86" r="10" fill="#SURFACE#"/>
</svg>""",
    },
    {
        "id": "home_house",
        "name": "Warm Home",
        "category": "story_emotion",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "home", "house", "family", "room", "real estate", "property", "interior", "decor",
            "living", "stay", "resort", "comfort", "safe", "welcome", "parents",
        ],
        "mood_vibes": ["warm", "story_emotion", "celebration"],
        "svg": """<svg viewBox="0 0 256 256">
  <polygon points="128,32 28,118 228,118" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
  <rect x="54" y="118" width="148" height="106" rx="10" fill="#SURFACE#" stroke="#INK#" stroke-width="8"/>
  <rect x="108" y="154" width="40" height="70" rx="6" fill="#PRIMARY#" stroke="#INK#" stroke-width="7"/>
  <rect x="70" y="140" width="26" height="26" rx="4" fill="#SECONDARY#" stroke="#INK#" stroke-width="5"/>
  <rect x="160" y="140" width="26" height="26" rx="4" fill="#SECONDARY#" stroke="#INK#" stroke-width="5"/>
</svg>""",
    },
    {
        "id": "mic_podcast",
        "name": "Studio Microphone",
        "category": "communication",
        "default_motion": "glow_pulse",
        "broad_themes": [
            "voice", "audio", "podcast", "speak", "talk", "interview", "mic", "sound", "story",
            "creator", "video", "content", "recording", "explain", "speech",
        ],
        "mood_vibes": ["communication", "modern", "authority"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="92" y="34" width="72" height="114" rx="36" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <line x1="106" y1="74" x2="150" y2="74" stroke="#INK#" stroke-width="6"/>
  <line x1="106" y1="96" x2="150" y2="96" stroke="#INK#" stroke-width="6"/>
  <path d="M68 118 C68 164 188 164 188 118" fill="none" stroke="#INK#" stroke-width="9"/>
  <line x1="128" y1="164" x2="128" y2="212" stroke="#INK#" stroke-width="9"/>
  <rect x="88" y="210" width="80" height="16" rx="8" fill="#SECONDARY#" stroke="#INK#" stroke-width="6"/>
</svg>""",
    },
    {
        "id": "video_camera",
        "name": "Cinema Camera",
        "category": "tech_ai",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "video", "camera", "shoot", "editing", "film", "reel", "shorts", "footage", "studio",
            "creator", "production", "b-roll", "a-roll", "vlog", "cinematic", "lens",
        ],
        "mood_vibes": ["modern", "tech_future", "product_showcase"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="34" y="80" width="136" height="106" rx="18" fill="#SECONDARY#" stroke="#INK#" stroke-width="8"/>
  <polygon points="170,112 224,84 224,182 170,154" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="102" cy="133" r="28" fill="#SURFACE#" stroke="#INK#" stroke-width="7"/>
  <circle cx="102" cy="133" r="12" fill="#ACCENT#"/>
  <circle cx="62" cy="104" r="8" fill="#ACCENT#"/>
</svg>""",
    },
    {
        "id": "target_bullseye",
        "name": "Target Bullseye",
        "category": "money_growth",
        "default_motion": "stamp_slam",
        "broad_themes": [
            "goal", "target", "focus", "aim", "exact", "precision", "strategy", "niche", "audience",
            "plan", "achieve", "accuracy", "perfect", "point", "mission",
        ],
        "mood_vibes": ["business_growth", "authority", "hype"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="128" cy="128" r="94" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
  <circle cx="128" cy="128" r="64" fill="#SURFACE#" stroke="#INK#" stroke-width="7"/>
  <circle cx="128" cy="128" r="34" fill="#PRIMARY#" stroke="#INK#" stroke-width="7"/>
  <circle cx="128" cy="128" r="12" fill="#INK#"/>
  <line x1="128" y1="128" x2="212" y2="44" stroke="#INK#" stroke-width="9"/>
  <polygon points="216,40 184,46 210,72" fill="#SECONDARY#" stroke="#INK#" stroke-width="5"/>
</svg>""",
    },
    {
        "id": "warning_triangle",
        "name": "Warning Alert",
        "category": "warning_hook",
        "default_motion": "ring_wiggle",
        "broad_themes": [
            "mistake", "warning", "avoid", "stop", "problem", "issue", "danger", "wrong", "trap",
            "careful", "don't", "never", "risk", "loss", "error", "myth", "scam", "alert",
        ],
        "mood_vibes": ["urgent", "warning_hook", "authority"],
        "svg": """<svg viewBox="0 0 256 256">
  <polygon points="128,28 228,214 28,214" fill="#PRIMARY#" stroke="#INK#" stroke-width="9"/>
  <rect x="118" y="92" width="20" height="68" rx="10" fill="#INK#"/>
  <circle cx="128" cy="186" r="12" fill="#ACCENT#" stroke="#INK#" stroke-width="5"/>
</svg>""",
    },
    {
        "id": "check_badge",
        "name": "Verified Checkmark",
        "category": "trust_authority",
        "default_motion": "stamp_slam",
        "broad_themes": [
            "yes", "right", "correct", "done", "approved", "verified", "check", "works", "proven",
            "simple", "easy", "ready", "success", "solution", "complete", "best",
        ],
        "mood_vibes": ["authority", "business_growth", "calm"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="128" cy="128" r="92" fill="#SECONDARY#" stroke="#INK#" stroke-width="9"/>
  <circle cx="128" cy="128" r="72" fill="#PRIMARY#" fill-opacity="0.28"/>
  <path d="M80 132 L114 166 L180 94" fill="none" stroke="#SURFACE#" stroke-width="18"/>
</svg>""",
    },
    {
        "id": "magnifying_glass",
        "name": "Discovery Magnifier",
        "category": "idea_insight",
        "default_motion": "pendulum_swing",
        "broad_themes": [
            "check", "look", "inspect", "search", "find", "discover", "review", "audit", "evaluate",
            "compare", "details", "secret", "hidden", "analysis", "research", "closer",
        ],
        "mood_vibes": ["idea_insight", "product_showcase", "authority"],
        "svg": """<svg viewBox="0 0 256 256">
  <line x1="164" y1="164" x2="224" y2="224" stroke="#INK#" stroke-width="22"/>
  <line x1="168" y1="168" x2="220" y2="220" stroke="#ACCENT#" stroke-width="12"/>
  <circle cx="112" cy="112" r="74" fill="#SECONDARY#" fill-opacity="0.35" stroke="#INK#" stroke-width="10"/>
  <circle cx="112" cy="112" r="56" fill="#SURFACE#" fill-opacity="0.55"/>
  <path d="M80 94 C86 78 102 72 118 74" fill="none" stroke="#SURFACE#" stroke-width="10"/>
</svg>""",
    },
    {
        "id": "key_secret",
        "name": "Golden Key",
        "category": "idea_insight",
        "default_motion": "pendulum_swing",
        "broad_themes": [
            "key", "secret", "unlock", "access", "solution", "formula", "framework", "open",
            "opportunity", "important", "main", "core", "essential", "trick",
        ],
        "mood_vibes": ["idea_insight", "authority", "business_growth"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="84" cy="128" r="46" fill="#PRIMARY#" stroke="#INK#" stroke-width="9"/>
  <circle cx="84" cy="128" r="18" fill="#SURFACE#" stroke="#INK#" stroke-width="6"/>
  <rect x="128" y="116" width="96" height="24" rx="8" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <rect x="176" y="140" width="18" height="32" rx="4" fill="#ACCENT#" stroke="#INK#" stroke-width="6"/>
  <rect x="202" y="140" width="18" height="22" rx="4" fill="#SECONDARY#" stroke="#INK#" stroke-width="6"/>
</svg>""",
    },
    {
        "id": "lock_secure",
        "name": "Security Lock",
        "category": "trust_authority",
        "default_motion": "stamp_slam",
        "broad_themes": [
            "lock", "secure", "private", "safe", "protect", "password", "data", "trust", "guarantee",
            "locked", "block", "exclusive", "members", "safety",
        ],
        "mood_vibes": ["authority", "tech_future", "warning_hook"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M84 114 L84 78 C84 48 172 48 172 78 L172 114" fill="none" stroke="#INK#" stroke-width="16"/>
  <rect x="52" y="108" width="152" height="118" rx="20" fill="#PRIMARY#" stroke="#INK#" stroke-width="9"/>
  <circle cx="128" cy="156" r="16" fill="#INK#"/>
  <rect x="120" y="164" width="16" height="30" rx="6" fill="#INK#"/>
</svg>""",
    },
    {
        "id": "chat_bubble",
        "name": "Speech Bubble",
        "category": "communication",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "comment", "ask", "question", "answer", "reply", "feedback", "opinion", "talk", "chat",
            "discuss", "review", "quote", "say", "tell", "message", "community",
        ],
        "mood_vibes": ["communication", "playful", "warm"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M40 58 C40 42 54 32 72 32 L184 32 C202 32 216 42 216 58 L216 154 C216 170 202 182 184 182 L114 182 L68 222 L76 182 L72 182 C54 182 40 170 40 154 Z" fill="#SURFACE#" stroke="#INK#" stroke-width="9"/>
  <circle cx="92" cy="108" r="14" fill="#PRIMARY#"/>
  <circle cx="128" cy="108" r="14" fill="#SECONDARY#"/>
  <circle cx="164" cy="108" r="14" fill="#ACCENT#"/>
</svg>""",
    },
    {
        "id": "star_burst",
        "name": "Hero Star",
        "category": "celebration",
        "default_motion": "glow_pulse",
        "broad_themes": [
            "star", "rating", "five star", "featured", "highlight", "special", "amazing", "awesome",
            "wow", "magic", "quality", "premium", "favorite", "shine", "hero",
        ],
        "mood_vibes": ["celebration", "hype", "playful", "product_showcase"],
        "svg": """<svg viewBox="0 0 256 256">
  <polygon points="128,22 156,92 232,98 174,148 192,222 128,182 64,222 82,148 24,98 100,92" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <polygon points="128,56 144,100 188,104 154,132 164,174 128,152 92,174 102,132 68,104 112,100" fill="#SURFACE#" fill-opacity="0.38"/>
</svg>""",
    },
    {
        "id": "sparkles_magic",
        "name": "AI Magic Sparkles",
        "category": "tech_ai",
        "default_motion": "glow_pulse",
        "broad_themes": [
            "ai", "magic", "automatic", "autopilot", "polish", "clean", "new", "fresh", "transform",
            "upgrade", "creative", "design", "style", "effect", "instant", "wow",
        ],
        "mood_vibes": ["tech_future", "playful", "modern"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M116 26 Q116 116 206 116 Q116 116 116 206 Q116 116 26 116 Q116 116 116 26 Z" fill="#PRIMARY#" stroke="#INK#" stroke-width="7"/>
  <path d="M196 144 Q196 184 236 184 Q196 184 196 224 Q196 184 156 184 Q196 184 196 144 Z" fill="#ACCENT#" stroke="#INK#" stroke-width="6"/>
  <circle cx="192" cy="54" r="14" fill="#SECONDARY#" stroke="#INK#" stroke-width="5"/>
</svg>""",
    },
    {
        "id": "crown_vip",
        "name": "VIP Crown",
        "category": "trust_authority",
        "default_motion": "float_bob",
        "broad_themes": [
            "king", "queen", "premium", "luxury", "vip", "pro", "master", "leader", "top", "best",
            "authority", "brand", "elite", "exclusive", "champion", "boss",
        ],
        "mood_vibes": ["authority", "hype", "celebration"],
        "svg": """<svg viewBox="0 0 256 256">
  <polygon points="36,184 24,84 84,126 128,54 172,126 232,84 220,184" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <rect x="36" y="184" width="184" height="28" rx="8" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
  <circle cx="128" cy="46" r="12" fill="#SECONDARY#" stroke="#INK#" stroke-width="5"/>
  <circle cx="26" cy="76" r="10" fill="#ACCENT#" stroke="#INK#" stroke-width="5"/>
  <circle cx="230" cy="76" r="10" fill="#ACCENT#" stroke="#INK#" stroke-width="5"/>
</svg>""",
    },
    {
        "id": "fire_flame",
        "name": "Trending Flame",
        "category": "energy_speed",
        "default_motion": "glow_pulse",
        "broad_themes": [
            "hot", "trending", "viral", "fire", "energy", "hype", "passion", "gym", "workout",
            "burn", "intense", "demand", "crazy", "explosive", "unstoppable",
        ],
        "mood_vibes": ["hype", "urgent", "energy_speed"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M132 22 C178 72 204 114 204 156 C204 198 172 230 128 230 C84 230 52 198 52 156 C52 120 74 92 94 74 C92 98 104 110 112 110 C106 82 118 46 132 22 Z" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
  <path d="M128 112 C154 142 164 162 164 182 C164 202 148 216 128 216 C108 216 92 202 92 182 C92 162 106 138 128 112 Z" fill="#PRIMARY#"/>
</svg>""",
    },
    {
        "id": "handshake_deal",
        "name": "Business Deal",
        "category": "money_growth",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "deal", "partner", "partnership", "client", "b2b", "dealer", "franchise", "agreement",
            "trust", "collaboration", "team", "join", "network", "bni", "business", "connect",
        ],
        "mood_vibes": ["business_growth", "authority", "warm"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="24" y="88" width="52" height="72" rx="10" fill="#SECONDARY#" stroke="#INK#" stroke-width="8"/>
  <rect x="180" y="88" width="52" height="72" rx="10" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
  <path d="M76 100 L124 84 L180 104 L180 154 L132 184 L76 152 Z" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <line x1="106" y1="138" x2="146" y2="162" stroke="#INK#" stroke-width="7"/>
  <line x1="120" y1="124" x2="158" y2="146" stroke="#INK#" stroke-width="7"/>
</svg>""",
    },
    {
        "id": "shopping_bag",
        "name": "Shopping Bag",
        "category": "money_growth",
        "default_motion": "pendulum_swing",
        "broad_themes": [
            "buy", "shop", "store", "order", "ecommerce", "product", "brand", "sale", "offer",
            "retail", "customer", "purchase", "market", "showroom", "package",
        ],
        "mood_vibes": ["product_showcase", "business_growth", "playful"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M88 86 C88 42 168 42 168 86" fill="none" stroke="#INK#" stroke-width="12"/>
  <polygon points="48,86 208,86 220,224 36,224" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="96" cy="116" r="10" fill="#INK#"/>
  <circle cx="160" cy="116" r="10" fill="#INK#"/>
  <path d="M96 116 C96 154 160 154 160 116" fill="none" stroke="#SURFACE#" stroke-width="9"/>
</svg>""",
    },
    {
        "id": "coffee_cup",
        "name": "Warm Coffee Cup",
        "category": "story_emotion",
        "default_motion": "float_bob",
        "broad_themes": [
            "morning", "coffee", "tea", "break", "relax", "daily", "lifestyle", "vlog", "chat",
            "casual", "routine", "cafe", "story", "simple", "start",
        ],
        "mood_vibes": ["warm", "calm", "travel_lifestyle"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M180 118 C216 118 216 174 176 174" fill="none" stroke="#INK#" stroke-width="12"/>
  <path d="M56 102 L180 102 L168 202 C166 216 154 224 140 224 L96 224 C82 224 70 216 68 202 Z" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <rect x="64" y="138" width="108" height="32" fill="#SURFACE#" fill-opacity="0.85"/>
  <path d="M92 78 Q84 56 96 42" fill="none" stroke="#SECONDARY#" stroke-width="8"/>
  <path d="M126 78 Q118 56 130 42" fill="none" stroke="#ACCENT#" stroke-width="8"/>
</svg>""",
    },
    {
        "id": "book_learn",
        "name": "Open Guide Book",
        "category": "idea_insight",
        "default_motion": "float_bob",
        "broad_themes": [
            "learn", "study", "course", "training", "guide", "book", "education", "tutorial", "lesson",
            "knowledge", "skill", "school", "college", "exam", "read", "story", "manual",
        ],
        "mood_vibes": ["idea_insight", "authority", "calm"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M32 68 C68 54 106 58 128 76 L128 206 C104 190 66 186 32 200 Z" fill="#SURFACE#" stroke="#INK#" stroke-width="8"/>
  <path d="M224 68 C188 54 150 58 128 76 L128 206 C152 190 190 186 224 200 Z" fill="#SURFACE#" stroke="#INK#" stroke-width="8"/>
  <line x1="54" y1="108" x2="106" y2="114" stroke="#PRIMARY#" stroke-width="9"/>
  <line x1="54" y1="138" x2="106" y2="144" stroke="#SECONDARY#" stroke-width="9"/>
  <line x1="150" y1="114" x2="202" y2="108" stroke="#ACCENT#" stroke-width="9"/>
  <line x1="150" y1="144" x2="202" y2="138" stroke="#PRIMARY#" stroke-width="9"/>
</svg>""",
    },
    {
        "id": "laptop_code",
        "name": "Laptop Workspace",
        "category": "tech_ai",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "laptop", "computer", "software", "website", "app", "dashboard", "online", "work",
            "editing", "studio", "tool", "demo", "tech", "saas", "code", "system",
        ],
        "mood_vibes": ["tech_future", "business_growth", "modern"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="46" y="48" width="164" height="118" rx="14" fill="#INK#"/>
  <rect x="58" y="60" width="140" height="94" rx="6" fill="#SURFACE#"/>
  <rect x="72" y="76" width="64" height="18" rx="5" fill="#PRIMARY#"/>
  <rect x="72" y="104" width="110" height="14" rx="5" fill="#SECONDARY#"/>
  <rect x="72" y="126" width="84" height="14" rx="5" fill="#ACCENT#"/>
  <polygon points="26,174 230,174 242,198 14,198" fill="#SECONDARY#" stroke="#INK#" stroke-width="7"/>
</svg>""",
    },
    {
        "id": "calendar_plan",
        "name": "Schedule Calendar",
        "category": "time_urgency",
        "default_motion": "stamp_slam",
        "broad_themes": [
            "date", "day", "week", "month", "year", "plan", "schedule", "event", "expo", "booking",
            "deadline", "launch", "milestone", "consistency", "daily", "calendar",
        ],
        "mood_vibes": ["business_growth", "urgent", "authority"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="40" y="54" width="176" height="168" rx="18" fill="#SURFACE#" stroke="#INK#" stroke-width="8"/>
  <rect x="40" y="54" width="176" height="48" rx="14" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
  <rect x="78" y="32" width="18" height="36" rx="8" fill="#INK#"/>
  <rect x="160" y="32" width="18" height="36" rx="8" fill="#INK#"/>
  <rect x="66" y="122" width="32" height="30" rx="6" fill="#PRIMARY#"/>
  <rect x="112" y="122" width="32" height="30" rx="6" fill="#SECONDARY#"/>
  <rect x="158" y="122" width="32" height="30" rx="6" fill="#PRIMARY#"/>
  <rect x="66" y="166" width="32" height="30" rx="6" fill="#SECONDARY#"/>
  <rect x="112" y="166" width="32" height="30" rx="6" fill="#ACCENT#"/>
</svg>""",
    },
    {
        "id": "magnet_hook",
        "name": "Audience Magnet",
        "category": "money_growth",
        "default_motion": "ring_wiggle",
        "broad_themes": [
            "attract", "hook", "leads", "customers", "attention", "viral", "pull", "retention",
            "engagement", "followers", "subscribers", "marketing", "magnetic",
        ],
        "mood_vibes": ["business_growth", "hype", "playful"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M62 64 L62 146 C62 194 194 194 194 146 L194 64 L156 64 L156 144 C156 164 100 164 100 144 L100 64 Z" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
  <rect x="62" y="54" width="38" height="34" fill="#SURFACE#" stroke="#INK#" stroke-width="7"/>
  <rect x="156" y="54" width="38" height="34" fill="#SURFACE#" stroke="#INK#" stroke-width="7"/>
  <polygon points="128,18 112,50 132,50 124,78 148,42 128,42" fill="#PRIMARY#" stroke="#INK#" stroke-width="4"/>
</svg>""",
    },
    {
        "id": "music_note",
        "name": "Rhythm & Audio Note",
        "category": "celebration",
        "default_motion": "float_bob",
        "broad_themes": [
            "music", "song", "dance", "vibe", "party", "celebration", "fun", "sound", "rhythm",
            "energy", "festival", "enjoy", "mood", "beats",
        ],
        "mood_vibes": ["celebration", "playful", "hype"],
        "svg": """<svg viewBox="0 0 256 256">
  <polygon points="106,54 206,36 206,68 106,86" fill="#ACCENT#" stroke="#INK#" stroke-width="7"/>
  <line x1="106" y1="54" x2="106" y2="186" stroke="#INK#" stroke-width="11"/>
  <line x1="206" y1="36" x2="206" y2="168" stroke="#INK#" stroke-width="11"/>
  <ellipse cx="82" cy="190" rx="30" ry="22" fill="#PRIMARY#" stroke="#INK#" stroke-width="8" transform="rotate(-18 82 190)"/>
  <ellipse cx="182" cy="172" rx="30" ry="22" fill="#SECONDARY#" stroke="#INK#" stroke-width="8" transform="rotate(-18 182 172)"/>
</svg>""",
    },
    {
        "id": "arrow_up_trend",
        "name": "Upward Breakout Arrow",
        "category": "money_growth",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "up", "grow", "increase", "higher", "better", "improve", "upgrade", "profit", "next",
            "level up", "boost", "gain", "rise", "more", "forward",
        ],
        "mood_vibes": ["business_growth", "hype", "authority"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="128" cy="128" r="96" fill="#PRIMARY#" fill-opacity="0.22" stroke="#INK#" stroke-width="7"/>
  <path d="M56 174 L112 122 L144 146 L196 76" fill="none" stroke="#ACCENT#" stroke-width="18"/>
  <polygon points="208,62 162,72 196,108" fill="#ACCENT#" stroke="#INK#" stroke-width="6"/>
</svg>""",
    },
    {
        "id": "thumb_up_like",
        "name": "Approval Thumbs Up",
        "category": "trust_authority",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "like", "good", "great", "approve", "recommend", "best", "agree", "super", "nice",
            "awesome", "love", "positive", "subscribe", "support", "yes",
        ],
        "mood_vibes": ["warm", "playful", "authority"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="34" y="114" width="46" height="104" rx="10" fill="#SECONDARY#" stroke="#INK#" stroke-width="8"/>
  <path d="M80 120 L114 48 C122 36 144 40 144 60 L138 100 L194 100 C210 100 220 114 216 130 L204 196 C200 210 188 218 174 218 L80 218 Z" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
</svg>""",
    },
    {
        "id": "gem_diamond",
        "name": "Premium Diamond",
        "category": "trust_authority",
        "default_motion": "tilt_3d",
        "broad_themes": [
            "gem", "diamond", "rare", "hidden gem", "valuable", "luxury", "premium", "unique",
            "special", "polished", "quality", "precious", "shine", "worth",
        ],
        "mood_vibes": ["authority", "travel_lifestyle", "product_showcase"],
        "svg": """<svg viewBox="0 0 256 256">
  <polygon points="64,46 192,46 230,104 128,220 26,104" fill="#SECONDARY#" stroke="#INK#" stroke-width="8"/>
  <polygon points="64,46 128,104 26,104" fill="#SURFACE#" fill-opacity="0.45"/>
  <polygon points="192,46 230,104 128,104" fill="#PRIMARY#" fill-opacity="0.45"/>
  <line x1="26" y1="104" x2="230" y2="104" stroke="#INK#" stroke-width="7"/>
  <line x1="128" y1="104" x2="128" y2="220" stroke="#INK#" stroke-width="6"/>
</svg>""",
    },
    {
        "id": "paper_plane",
        "name": "Send Paper Plane",
        "category": "communication",
        "default_motion": "slide_peek",
        "broad_themes": [
            "send", "share", "dm", "forward", "message", "fast", "deliver", "launch", "outreach",
            "email", "newsletter", "viral", "spread", "connect",
        ],
        "mood_vibes": ["communication", "playful", "modern"],
        "svg": """<svg viewBox="0 0 256 256">
  <polygon points="24,114 230,36 168,222 118,154" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <polygon points="230,36 118,154 114,208 144,174" fill="#SECONDARY#" stroke="#INK#" stroke-width="6"/>
  <line x1="230" y1="36" x2="118" y2="154" stroke="#INK#" stroke-width="7"/>
</svg>""",
    },
    {
        "id": "bell_notify",
        "name": "Notification Bell",
        "category": "time_urgency",
        "default_motion": "ring_wiggle",
        "broad_themes": [
            "bell", "alert", "reminder", "subscribe", "follow", "notify", "update", "news",
            "attention", "don't miss", "important", "announcement", "breaking",
        ],
        "mood_vibes": ["urgent", "communication", "hype"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="128" cy="204" r="22" fill="#ACCENT#" stroke="#INK#" stroke-width="7"/>
  <path d="M128 36 C82 36 62 72 62 118 L44 176 L212 176 L194 118 C194 72 174 36 128 36 Z" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <line x1="36" y1="176" x2="220" y2="176" stroke="#INK#" stroke-width="10"/>
  <circle cx="192" cy="56" r="18" fill="#ACCENT#" stroke="#SURFACE#" stroke-width="5"/>
</svg>""",
    },
    {
        "id": "hourglass_sand",
        "name": "Time Hourglass",
        "category": "time_urgency",
        "default_motion": "pendulum_swing",
        "broad_themes": [
            "waiting", "patience", "time", "limited", "deadline", "slow", "hours", "years",
            "long term", "future", "before", "after", "countdown",
        ],
        "mood_vibes": ["urgent", "authority", "story_emotion"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="52" y="28" width="152" height="22" rx="8" fill="#INK#"/>
  <rect x="52" y="206" width="152" height="22" rx="8" fill="#INK#"/>
  <path d="M68 50 L188 50 L140 128 L188 206 L68 206 L116 128 Z" fill="#SURFACE#" stroke="#INK#" stroke-width="8"/>
  <polygon points="86,66 170,66 128,118" fill="#PRIMARY#"/>
  <polygon points="84,196 172,196 128,154" fill="#ACCENT#"/>
</svg>""",
    },
    {
        "id": "medal_ribbon",
        "name": "Excellence Medal",
        "category": "trust_authority",
        "default_motion": "pendulum_swing",
        "broad_themes": [
            "certified", "award", "rank", "best", "top", "quality", "medal", "achievement",
            "proud", "honor", "winner", "first", "number one", "expert",
        ],
        "mood_vibes": ["authority", "celebration", "business_growth"],
        "svg": """<svg viewBox="0 0 256 256">
  <polygon points="82,148 54,232 96,210 116,232 124,158" fill="#ACCENT#" stroke="#INK#" stroke-width="7"/>
  <polygon points="174,148 202,232 160,210 140,232 132,158" fill="#SECONDARY#" stroke="#INK#" stroke-width="7"/>
  <circle cx="128" cy="102" r="68" fill="#PRIMARY#" stroke="#INK#" stroke-width="9"/>
  <polygon points="128,58 139,88 170,90 146,108 154,138 128,122 102,138 110,108 86,90 117,88" fill="#SURFACE#"/>
</svg>""",
    },
    {
        "id": "wallet_cash",
        "name": "Savings Wallet",
        "category": "money_growth",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "wallet", "cash", "save", "savings", "budget", "affordable", "cheap", "emi",
            "payment", "spend", "expense", "finance", "pocket", "value",
        ],
        "mood_vibes": ["business_growth", "product_showcase", "warm"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="34" y="64" width="184" height="142" rx="20" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <path d="M56 64 L168 38 L184 64 Z" fill="#SECONDARY#" stroke="#INK#" stroke-width="7"/>
  <rect x="148" y="112" width="76" height="48" rx="14" fill="#ACCENT#" stroke="#INK#" stroke-width="8"/>
  <circle cx="174" cy="136" r="10" fill="#SURFACE#"/>
</svg>""",
    },
    {
        "id": "globe_world",
        "name": "Global Network",
        "category": "travel_lifestyle",
        "default_motion": "orbit_drift",
        "broad_themes": [
            "world", "global", "international", "india", "country", "everywhere", "network",
            "online", "export", "market", "earth", "planet", "wide",
        ],
        "mood_vibes": ["tech_future", "travel_lifestyle", "authority"],
        "svg": """<svg viewBox="0 0 256 256">
  <circle cx="128" cy="128" r="94" fill="#SECONDARY#" stroke="#INK#" stroke-width="9"/>
  <ellipse cx="128" cy="128" rx="46" ry="94" fill="none" stroke="#SURFACE#" stroke-width="7"/>
  <line x1="36" y1="128" x2="220" y2="128" stroke="#SURFACE#" stroke-width="7"/>
  <line x1="50" y1="82" x2="206" y2="82" stroke="#SURFACE#" stroke-width="6"/>
  <line x1="50" y1="174" x2="206" y2="174" stroke="#SURFACE#" stroke-width="6"/>
  <circle cx="164" cy="92" r="16" fill="#PRIMARY#" stroke="#INK#" stroke-width="5"/>
</svg>""",
    },
    {
        "id": "sun_shine",
        "name": "Bright Sun",
        "category": "travel_lifestyle",
        "default_motion": "glow_pulse",
        "broad_themes": [
            "sun", "sunny", "bright", "morning", "day", "solar", "clean energy", "summer",
            "positive", "warm", "fresh", "new day", "hope", "happy",
        ],
        "mood_vibes": ["warm", "travel_lifestyle", "calm"],
        "svg": """<svg viewBox="0 0 256 256">
  <line x1="128" y1="18" x2="128" y2="48" stroke="#ACCENT#" stroke-width="11"/>
  <line x1="128" y1="208" x2="128" y2="238" stroke="#ACCENT#" stroke-width="11"/>
  <line x1="18" y1="128" x2="48" y2="128" stroke="#ACCENT#" stroke-width="11"/>
  <line x1="208" y1="128" x2="238" y2="128" stroke="#ACCENT#" stroke-width="11"/>
  <line x1="48" y1="48" x2="70" y2="70" stroke="#PRIMARY#" stroke-width="10"/>
  <line x1="186" y1="186" x2="208" y2="208" stroke="#PRIMARY#" stroke-width="10"/>
  <line x1="208" y1="48" x2="186" y2="70" stroke="#PRIMARY#" stroke-width="10"/>
  <line x1="70" y1="186" x2="48" y2="208" stroke="#PRIMARY#" stroke-width="10"/>
  <circle cx="128" cy="128" r="56" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="112" cy="112" r="14" fill="#SURFACE#" fill-opacity="0.55"/>
</svg>""",
    },
    {
        "id": "leaf_eco",
        "name": "Eco Green Leaf",
        "category": "mobility_auto",
        "default_motion": "float_bob",
        "broad_themes": [
            "eco", "green", "nature", "organic", "clean", "electric", "ev", "zero emission",
            "healthy", "fresh", "environment", "natural", "village", "plant", "sustainable",
        ],
        "mood_vibes": ["calm", "travel_lifestyle", "product_showcase"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M52 204 C44 106 106 42 210 42 C210 146 146 212 52 204 Z" fill="#SECONDARY#" stroke="#INK#" stroke-width="8"/>
  <path d="M44 212 Q112 146 196 58" fill="none" stroke="#INK#" stroke-width="9"/>
  <line x1="110" y1="146" x2="104" y2="104" stroke="#SURFACE#" stroke-width="7"/>
  <line x1="142" y1="114" x2="176" y2="120" stroke="#SURFACE#" stroke-width="7"/>
</svg>""",
    },
    {
        "id": "wrench_fix",
        "name": "Service & Fix Tool",
        "category": "tech_ai",
        "default_motion": "pendulum_swing",
        "broad_themes": [
            "fix", "repair", "service", "maintenance", "solve", "build", "tool", "settings",
            "customize", "configure", "support", "mechanic", "workshop", "engineer",
        ],
        "mood_vibes": ["authority", "tech_future", "product_showcase"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M168 38 C142 38 122 58 122 84 C122 92 124 98 126 104 L46 184 C36 194 36 210 46 220 C56 230 72 230 82 220 L162 140 C168 142 174 144 182 144 C208 144 228 124 228 98 L194 106 L174 86 L182 52 C178 42 172 38 168 38 Z" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="64" cy="202" r="10" fill="#SURFACE#"/>
</svg>""",
    },
    {
        "id": "puzzle_piece",
        "name": "Missing Puzzle Piece",
        "category": "idea_insight",
        "default_motion": "rubber_pop",
        "broad_themes": [
            "fit", "match", "missing", "solution", "connect", "integrate", "strategy", "team",
            "combine", "part", "piece", "complete", "together", "puzzle",
        ],
        "mood_vibes": ["idea_insight", "business_growth", "playful"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="48" y="76" width="132" height="132" rx="18" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="114" cy="64" r="28" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="192" cy="142" r="28" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <circle cx="114" cy="142" r="22" fill="#SURFACE#" fill-opacity="0.45"/>
</svg>""",
    },
    {
        "id": "clapperboard",
        "name": "Director Clapperboard",
        "category": "tech_ai",
        "default_motion": "stamp_slam",
        "broad_themes": [
            "edit", "editing", "director", "scene", "cut", "reel", "shorts", "video", "studio",
            "production", "script", "content", "creator", "shoot", "action",
        ],
        "mood_vibes": ["modern", "hype", "tech_future"],
        "svg": """<svg viewBox="0 0 256 256">
  <rect x="34" y="94" width="188" height="124" rx="14" fill="#INK#"/>
  <rect x="34" y="54" width="188" height="42" rx="8" fill="#SURFACE#" stroke="#INK#" stroke-width="7"/>
  <polygon points="56,54 88,54 70,96 38,96" fill="#PRIMARY#"/>
  <polygon points="116,54 148,54 130,96 98,96" fill="#ACCENT#"/>
  <polygon points="176,54 208,54 190,96 158,96" fill="#SECONDARY#"/>
  <line x1="56" y1="142" x2="200" y2="142" stroke="#SURFACE#" stroke-width="8"/>
  <line x1="56" y1="176" x2="154" y2="176" stroke="#PRIMARY#" stroke-width="8"/>
</svg>""",
    },
    {
        "id": "hand_wave",
        "name": "Friendly Hello Wave",
        "category": "communication",
        "default_motion": "ring_wiggle",
        "broad_themes": [
            "hello", "hi", "welcome", "namaste", "vanakkam", "friends", "guys", "everyone",
            "intro", "meet", "greet", "start", "hey", "people",
        ],
        "mood_vibes": ["warm", "celebration", "playful"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M74 138 L74 72 C74 58 94 58 94 72 L94 116 L102 54 C102 40 124 40 124 54 L124 114 L136 58 C136 44 158 44 158 58 L156 118 L172 78 C176 66 196 72 192 86 L178 164 C174 200 148 222 114 222 C84 222 60 198 54 166 L44 128 C40 114 60 108 66 122 Z" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <path d="M36 68 Q48 44 70 36" fill="none" stroke="#ACCENT#" stroke-width="8"/>
  <path d="M198 46 Q216 56 222 76" fill="none" stroke="#SECONDARY#" stroke-width="8"/>
</svg>""",
    },
    {
        "id": "headset_support",
        "name": "Customer Support Headset",
        "category": "communication",
        "default_motion": "float_bob",
        "broad_themes": [
            "support", "help", "service", "customer", "care", "call", "agent", "assistant",
            "guide", "consultation", "booking", "desk", "listen", "feedback",
        ],
        "mood_vibes": ["communication", "authority", "warm"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M54 132 C54 72 202 72 202 132" fill="none" stroke="#INK#" stroke-width="14"/>
  <rect x="34" y="118" width="36" height="66" rx="14" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <rect x="186" y="118" width="36" height="66" rx="14" fill="#PRIMARY#" stroke="#INK#" stroke-width="8"/>
  <path d="M204 184 C204 214 166 220 138 220" fill="none" stroke="#INK#" stroke-width="9"/>
  <rect x="114" y="208" width="36" height="22" rx="10" fill="#ACCENT#" stroke="#INK#" stroke-width="6"/>
</svg>""",
    },
    {
        "id": "shopping_cart",
        "name": "Order Cart",
        "category": "money_growth",
        "default_motion": "slide_peek",
        "broad_themes": [
            "cart", "checkout", "order", "buy", "store", "shop", "ecommerce", "catalog",
            "product", "products", "delivery", "discount", "offer", "stock",
        ],
        "mood_vibes": ["business_growth", "product_showcase", "playful"],
        "svg": """<svg viewBox="0 0 256 256">
  <path d="M28 56 L62 56 L84 166 L198 166 L220 84 L74 84" fill="#PRIMARY#" fill-opacity="0.3" stroke="#INK#" stroke-width="10"/>
  <polygon points="78,90 212,90 194,160 88,160" fill="#SECONDARY#" stroke="#INK#" stroke-width="7"/>
  <circle cx="102" cy="204" r="18" fill="#ACCENT#" stroke="#INK#" stroke-width="7"/>
  <circle cx="184" cy="204" r="18" fill="#ACCENT#" stroke="#INK#" stroke-width="7"/>
</svg>""",
    },
]
