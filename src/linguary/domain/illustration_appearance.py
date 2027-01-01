"""Resolve chronological visual facts and compatible character cards by slot."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
import re
from typing import Literal

from linguary.domain.content_plan import canonical_sha

type VisualSlot = Literal[
    "silhouette", "hair", "face", "upper", "lower", "footwear",
    "headwear", "accessory", "mark", "surface",
]
type FormFamily = Literal["human", "nonhuman"]
type AgeBand = Literal["infant", "child", "adolescent", "adult"]
type TemporalScope = Literal["permanent", "state_change", "episodic"]
type FactOperation = Literal["set", "clear"]

APPEARANCE_RULES_VERSION = 8
FORM_KEY_RULES_VERSION = 2
VISUAL_SLOT_ORDER = (
    "silhouette", "hair", "face", "upper", "lower", "footwear",
    "headwear", "accessory", "mark", "surface",
)
BASIC_CLOTHING_SLOTS: frozenset[VisualSlot] = frozenset({"upper", "lower", "footwear"})
_FACIAL_HAIR_RE = re.compile(
    r"\b(?:facial\s+hair|beard|bearded|mustache|moustache|mustached|moustached|"
    r"whiskers|goatee|stubble|sideburns|mutton\s*chops)\b",
    re.IGNORECASE,
)
_EXPLICIT_HEAD_HAIR_RE = re.compile(
    r"\b(?:hair|haired|locks|curls|bun|ponytail|bangs|fringe|bald|balding|mane|tresses|"
    r"ringlets|plait|plaits|dreadlocks|pigtail|pigtails|bob|waves|afro|buzzcut|"
    r"chignon|topknot|updo|quiff|cowlick|mohawk|parting)\b",
    re.IGNORECASE,
)
_BRAID_RE = re.compile(r"\b(?:braid|braids)\b", re.IGNORECASE)
_FACIAL_HAIR_PHRASE_RE = re.compile(r"\bfacial\s+hair\b", re.IGNORECASE)
_HAIR_COLOR_RE = re.compile(
    r"\b(?:black|jet-black|dark|brown|chestnut|auburn|ginger|red|reddish|blonde?|fair|golden|gold|"
    r"yellow|white|silver|gr[ae]y|sandy|mousy|tawny|ash|pale|platinum|copper|flaxen|raven|snowy|grizzled|salt-and-pepper)\b",
    re.IGNORECASE,
)
_HAIR_TEXTURE_RE = re.compile(
    r"\b(?:unruly|untidy|messy|wild|spiky|curly|wavy|straight|bushy|thick|thin|fine|coarse|sleek|"
    r"smooth|shaggy|tousled|tangled|matted|fluffy|frizzy|wispy|silky|greasy|lank|oily|glossy|kinky)\b",
    re.IGNORECASE,
)
_HAIR_STYLE_RE = re.compile(
    r"\b(?:fringe|bangs|bun|ponytail|pigtails?|braids?|plaits?|dreadlocks|bob|afro|buzzcut|ringlets|"
    r"cropped|trimmed|parted|parting|swept|combed|slicked|chignon|topknot|updo|quiff|cowlick|mohawk|"
    r"long|short|crew\s+cut|bowl\s+cut|shoulder-length|waist-length|chin-length)\b",
    re.IGNORECASE,
)
_HAIR_ABSENCE_RE = re.compile(r"\b(?:bald|balding|shaved)\b", re.IGNORECASE)
_HAIR_CURLS_NOUN_RE = re.compile(r"\bcurls\b", re.IGNORECASE)
_GENERAL_HAIR_NOUN_RE = re.compile(r"\b(?:hair|haired|locks|tresses|mane)\b", re.IGNORECASE)
_EYEBROWS_RE = re.compile(r"\b(?:eyebrows?|brows)\b", re.IGNORECASE)
_FACE_EYES_RE = re.compile(r"\b(?:eyes?|eyed|eyelashes?|eyelids?|gaze|pupils?|irises?|iris)\b", re.IGNORECASE)
_EYE_WORD_RE = re.compile(r"\b(?:eyes?|eyed)\b", re.IGNORECASE)
_EYE_COLOR_RE = re.compile(
    r"\b(?:green|emerald|blue|azure|brown|hazel|amber|gr[ae]y|black|dark|pale|violet|golden|yellow|red|steely|chestnut|honey|copper|silver)\b",
    re.IGNORECASE,
)
_TRANSIENT_EYE_STATE_RE = re.compile(r"\b(?:rimmed|bloodshot|teary|tearful|watery|swollen|puffy|squinting|narrowed|widened)\b", re.IGNORECASE)
_FACE_FEATURES_RE = re.compile(
    r"\b(?:face|faced|cheeks?|cheekbones?|noses?|nostrils?|chin|jaw|jawline|mouth|lips?|teeth|tooth|"
    r"smile|grin|forehead|temples?|wrinkles?|wrinkled|lined|complexion|skin|pallor|ruddy|flushed|"
    r"freckles?|freckled|dimples?|ears?|features?|visage|countenance|profile|snout|beak|muzzle)\b",
    re.IGNORECASE,
)
_SILHOUETTE_BUILD_RE = re.compile(
    r"\b(?:tall|short|tiny|small|little|big|large|huge|giant|gigantic|enormous|massive|colossal|thin|"
    r"skinny|slender|slim|lean|slight|wiry|gaunt|lanky|scrawny|frail|bony|fat|plump|chubby|stout|"
    r"rotund|portly|round|beefy|burly|stocky|heavy|heavyset|hefty|bulky|sturdy|muscular|athletic|"
    r"petite|diminutive|stature|build|built|frame|figure|silhouette|posture|proportions?|height|size|"
    r"overweight|underweight|compact|upright)\b",
    re.IGNORECASE,
)
_SILHOUETTE_OVERALL_RE = re.compile(
    r"\b(?:tall|stature|build|built|frame|figure|silhouette|posture|proportions?|height|body|"
    r"overweight|underweight|petite|diminutive)\b",
    re.IGNORECASE,
)
_SILHOUETTE_DETAIL_RE = re.compile(
    r"\b(?:knees?|neck|shoulders?|arms?|hands?|fingers?|legs?|feet|foot|waist|chest|belly|stomach|"
    r"back|hunch|hunched|stoop|stooped|spine|hips?|wrists?|ankles?|elbows?|tail|wings?|claws?|paws?|"
    r"horns?|limbs?|knuckles?|heads?|bottoms?)\b",
    re.IGNORECASE,
)
_ALL_FACETS_BY_SLOT: dict[VisualSlot, frozenset[str]] = {
    "hair": frozenset({"head_color", "head_texture", "head_style", "facial", "eyebrows"}),
    "face": frozenset({"face_features", "face_eyes", "face_eyebrows"}),
    "silhouette": frozenset({"silhouette_build", "silhouette_detail"}),
}
_INDELIBLE_SLOTS: frozenset[VisualSlot] = frozenset({"mark", "hair", "face"})
_FACET_SORT_ORDER = {
    "silhouette_build": 0, "silhouette_detail": 1,
    "head_color": 0, "head_texture": 1, "head_style": 2, "facial": 3, "eyebrows": 4,
    "face_features": 0, "face_eyes": 1, "face_eyebrows": 2,
}
_COLOR_WORD_RE = re.compile(
    r"\b(?:black|dark|brown|chestnut|auburn|ginger|red|reddish|crimson|scarlet|maroon|burgundy|"
    r"blonde?|fair|golden|gold|yellow|amber|honey|orange|white|silver|gr[ae]y|sandy|mousy|"
    r"tawny|ash|pale|platinum|copper|bronze|flaxen|raven|snowy|grizzled|green|emerald|olive|"
    r"blue|azure|navy|steely|teal|turquoise|hazel|violet|purple|lavender|pink|beige|tan|khaki|cream)\b",
    re.IGNORECASE,
)
_GENERAL_ABSENCE_RE = re.compile(r"\b(?:clean-shaven|shaven|missing|without)\b", re.IGNORECASE)
_HAIR_SHORT_RE = re.compile(r"\b(?:short|cropped|trimmed|buzzcut|crew\s+cut|bowl\s+cut|bob|chin-length)\b", re.IGNORECASE)
_HAIR_LONG_RE = re.compile(r"\b(?:long|shoulder-length|waist-length|flowing)\b", re.IGNORECASE)
_HAIR_DISTINCT_STYLE_RE = re.compile(
    r"\b(?:buzzcut|cropped|mohawk|bob|afro|ponytail|bun|pigtails?|braids?|plaits?|dreadlocks|crew\s+cut|bowl\s+cut)\b",
    re.IGNORECASE,
)
_HEIGHT_WORD_RE = re.compile(r"\b(?:tall|short)\b", re.IGNORECASE)
_SIL_TALL_RE = re.compile(r"\b(?:tall|giant|gigantic|enormous|colossal)\b", re.IGNORECASE)
_SIL_SHORT_RE = re.compile(r"\b(?:short|tiny|small|little|petite|diminutive)\b", re.IGNORECASE)
_SIL_THIN_RE = re.compile(r"\b(?:thin|skinny|slender|slim|lean|gaunt|lanky|scrawny|frail|bony|underweight)\b", re.IGNORECASE)
_SIL_HEAVY_RE = re.compile(r"\b(?:fat|plump|chubby|stout|rotund|portly|beefy|burly|heavy|heavyset|hefty|bulky|overweight)\b", re.IGNORECASE)
_GARMENT_SHORT_RE = re.compile(r"\bshort\b", re.IGNORECASE)
_GARMENT_LONG_RE = re.compile(r"\blong\b", re.IGNORECASE)
_UNDERFOOTWEAR_RE = re.compile(
    r"\b(?:socks?|stockings?|tights|barefoot|bare\s+feet)\b",
    re.IGNORECASE,
)
_OUTER_FOOTWEAR_RE = re.compile(
    r"\b(?:shoes?|boots?|trainers?|sneakers?|slippers?|sandals?|clogs?|loafers?)\b",
    re.IGNORECASE,
)
_FACT_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "with", "of", "on", "in", "at", "to", "for", "from", "by",
    "his", "her", "their", "its", "has", "have", "had", "is", "are", "was", "were", "be",
    "wears", "wearing", "very", "quite", "rather", "some", "much", "more", "most", "too",
    "that", "which", "who", "as", "like", "almost", "about", "around", "over", "under",
})


def is_underfootwear_only(description_en: str) -> bool:
    """Return True when footwear text names only socks/stockings/tights/bare feet without outer footwear."""
    return bool(_UNDERFOOTWEAR_RE.search(description_en)) and not bool(
        _OUTER_FOOTWEAR_RE.search(description_en)
    )


def build_form_key(family: FormFamily | None, form_class_en: str, age_band: AgeBand | None = None) -> str:
    """Compute a deterministic form key; human forms with an explicit age_band get distinct era keys."""
    if family == "human":
        return canonical_sha(("human", "human", age_band) if age_band is not None else ("human", "human"))[:16]
    cleaned = " ".join(re.sub(r"[^\w\s-]+", " ", form_class_en.casefold()).split())
    return canonical_sha((family, cleaned))[:16]


LEGACY_HUMAN_FORM_KEY = build_form_key("human", "human", None)
TIME_JUMP_FORM_KEY = build_form_key(None, "time jump", None)
_HUMAN_ERA_FORM_KEYS: frozenset[str] = frozenset(
    {LEGACY_HUMAN_FORM_KEY, *(build_form_key("human", "human", a) for a in ("infant", "child", "adolescent", "adult"))}
)


def _hair_coarse_facets(text: str) -> frozenset[str]:
    has_eyebrows = bool(_EYEBROWS_RE.search(text))
    has_facial = bool(_FACIAL_HAIR_RE.search(text))
    cleaned = _EYEBROWS_RE.sub(" ", _FACIAL_HAIR_PHRASE_RE.sub(" ", text))
    has_head = bool(_EXPLICIT_HEAD_HAIR_RE.search(cleaned)) or (
        not has_facial
        and not has_eyebrows
        and bool(_BRAID_RE.search(cleaned) or _HAIR_ABSENCE_RE.search(cleaned))
    )
    coarse: set[str] = set()
    if has_head:
        coarse.add("head")
    if has_facial:
        coarse.add("facial")
    if has_eyebrows:
        coarse.add("eyebrows")
    return frozenset(coarse) if coarse else frozenset({"head", "facial", "eyebrows"})


def _slot_facets(
    slot: VisualSlot,
    part: VisualPart,
    *,
    temporal_scope: TemporalScope | None,
    operation: FactOperation,
) -> frozenset[str]:
    all_facets = _ALL_FACETS_BY_SLOT[slot]
    if operation == "clear":
        return all_facets
    text = part.description_en
    if slot == "hair":
        coarse = _hair_coarse_facets(text)
        result: set[str] = set()
        if "facial" in coarse:
            result.add("facial")
        if "eyebrows" in coarse:
            result.add("eyebrows")
        if "head" in coarse:
            if temporal_scope != "permanent" or _HAIR_ABSENCE_RE.search(text):
                result.update({"head_color", "head_texture", "head_style"})
            else:
                cleaned = _EYEBROWS_RE.sub(" ", _FACIAL_HAIR_PHRASE_RE.sub(" ", text))
                has_color = bool(_HAIR_COLOR_RE.search(cleaned))
                has_texture = bool(_HAIR_TEXTURE_RE.search(cleaned))
                has_style = bool(_HAIR_STYLE_RE.search(cleaned))
                head_facets: set[str] = set()
                if has_color:
                    head_facets.add("head_color")
                if has_texture and not (has_style and not _GENERAL_HAIR_NOUN_RE.search(cleaned)):
                    head_facets.add("head_texture")
                if has_style:
                    head_facets.add("head_style")
                if not head_facets:
                    head_facets.update({"head_color", "head_texture", "head_style"})
                result.update(head_facets)
        return frozenset(result) if result else all_facets
    if temporal_scope != "permanent":
        return all_facets
    if slot == "face":
        has_eyes = bool(_FACE_EYES_RE.search(text))
        has_eyebrows = bool(_EYEBROWS_RE.search(text))
        has_features = bool(_FACE_FEATURES_RE.search(text))
        face_facets: set[str] = set()
        if has_features:
            face_facets.add("face_features")
        if has_eyes:
            face_facets.add("face_eyes")
        if has_eyebrows:
            face_facets.add("face_eyebrows")
        return frozenset(face_facets) if face_facets else all_facets
    if slot == "silhouette":
        has_build, has_detail = bool(_SILHOUETTE_BUILD_RE.search(text)), bool(_SILHOUETTE_DETAIL_RE.search(text))
        if has_detail:
            if not has_build:
                return frozenset({"silhouette_detail"})
            if _SILHOUETTE_OVERALL_RE.search(text):
                return all_facets
            head_clause = re.split(r"[;]|\bwith\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
            if _SILHOUETTE_BUILD_RE.search(head_clause) and not _SILHOUETTE_DETAIL_RE.search(head_clause):
                return all_facets
            return frozenset({"silhouette_detail"})
        return frozenset({"silhouette_build"}) if has_build else all_facets
    return all_facets


def _fact_words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.casefold())


def _normalize_keyword(word: str) -> str:
    if word == "bearded":
        return "beard"
    if word in {"mustached", "moustached", "moustache"}:
        return "mustache"
    if word == "haired":
        return "hair"
    if word == "gray":
        return "grey"
    if word == "blond":
        return "blonde"
    if word == "golden":
        return "gold"
    if word == "reddish":
        return "red"
    if word == "glasses":
        return "glasses"
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _fact_keywords(text: str) -> frozenset[str]:
    return frozenset(
        _normalize_keyword(w)
        for w in _fact_words(text)
        if w not in _FACT_STOPWORDS
    )


def _extract_colors(text: str) -> frozenset[str]:
    return frozenset(_normalize_keyword(m.group(0).casefold()) for m in _COLOR_WORD_RE.finditer(text))


def _has_permanent_conflict(slot: VisualSlot, earlier_text: str, later_text: str) -> bool:
    if slot == "hair" and _HAIR_ABSENCE_RE.search(later_text):
        return True
    if _GENERAL_ABSENCE_RE.search(later_text) and not _GENERAL_ABSENCE_RE.search(earlier_text):
        return True
    if _extract_colors(later_text) - _extract_colors(earlier_text):
        return True
    if slot == "hair":
        earlier_short, later_short = bool(_HAIR_SHORT_RE.search(earlier_text)), bool(_HAIR_SHORT_RE.search(later_text))
        earlier_long, later_long = bool(_HAIR_LONG_RE.search(earlier_text)), bool(_HAIR_LONG_RE.search(later_text))
        if (earlier_short and later_long) or (earlier_long and later_short):
            return True
        later_styles = {
            _normalize_keyword(m.group(0).casefold())
            for m in _HAIR_DISTINCT_STYLE_RE.finditer(later_text)
        }
        earlier_styles = {
            _normalize_keyword(m.group(0).casefold())
            for m in _HAIR_DISTINCT_STYLE_RE.finditer(earlier_text)
        }
        if later_styles - earlier_styles:
            return True
    elif slot == "silhouette":
        if (
            (_SIL_TALL_RE.search(earlier_text) and _SIL_SHORT_RE.search(later_text))
            or (_SIL_SHORT_RE.search(earlier_text) and _SIL_TALL_RE.search(later_text))
        ):
            return True
        if (
            (_SIL_THIN_RE.search(earlier_text) and _SIL_HEAVY_RE.search(later_text))
            or (_SIL_HEAVY_RE.search(earlier_text) and _SIL_THIN_RE.search(later_text))
        ):
            return True
    elif slot in {"upper", "lower"}:
        if (
            (_GARMENT_SHORT_RE.search(earlier_text) and _GARMENT_LONG_RE.search(later_text))
            or (_GARMENT_LONG_RE.search(earlier_text) and _GARMENT_SHORT_RE.search(later_text))
        ):
            return True
    return False


def _should_prefer_earlier_permanent(
    *,
    slot: VisualSlot,
    earlier_text: str,
    later_text: str,
    earlier_facets: frozenset[str],
    later_facets: frozenset[str],
) -> bool:
    if _has_permanent_conflict(slot, earlier_text, later_text):
        return False
    if later_facets < earlier_facets:
        later_kw = _fact_keywords(later_text)
        return bool(later_kw) and later_kw <= _fact_keywords(earlier_text)
    if later_facets == earlier_facets:
        earlier_words = _fact_words(earlier_text)
        later_words = _fact_words(later_text)
        if len(earlier_words) >= len(later_words) + 3:
            return True
        if (
            slot == "silhouette"
            and _HEIGHT_WORD_RE.search(earlier_text)
            and not _HEIGHT_WORD_RE.search(later_text)
        ):
            return True
    return False


@dataclass(frozen=True, slots=True)
class _AcceptedFact:
    faceted_slot: VisualSlot | None
    facets: frozenset[str]
    part: VisualPart
    temporal_scope: TemporalScope | None


def _is_human_source_fact(
    current: FormEvidence,
    positions: Sequence[str],
    by_position: dict[str, FormEvidence | None],
    position: str,
    form_key: str | None,
) -> bool:
    if current.family != "human":
        return False
    index = bisect_right(positions, position) - 1
    if index < 0:
        return form_key in _HUMAN_ERA_FORM_KEYS
    previous = by_position[positions[index]]
    if previous is None or previous.family != "human":
        return False
    return form_key is None or form_key == previous.form_key or form_key in _HUMAN_ERA_FORM_KEYS


def _is_indelible_human_fact(
    current: FormEvidence,
    positions: Sequence[str],
    by_position: dict[str, FormEvidence | None],
    position: str,
    form_key: str | None,
    part: VisualPart,
    *,
    temporal_scope: TemporalScope | None,
    operation: FactOperation,
) -> bool:
    if temporal_scope != "permanent" or operation != "set":
        return False
    if not _is_human_source_fact(current, positions, by_position, position, form_key):
        return False
    if part.slots == ("mark",):
        return True
    text = part.description_en
    if part.slots == ("hair",):
        return (
            not _FACIAL_HAIR_RE.search(text)
            and not _HAIR_ABSENCE_RE.search(text)
            and bool(_HAIR_COLOR_RE.search(text))
            and not _HAIR_STYLE_RE.search(text)
            and not _HAIR_CURLS_NOUN_RE.search(text)
        )
    if part.slots == ("face",):
        return (
            bool(_EYE_WORD_RE.search(text))
            and bool(_EYE_COLOR_RE.search(text))
            and not _TRANSIENT_EYE_STATE_RE.search(text)
            and not _FACE_FEATURES_RE.search(text)
        )
    return False


def _fact_matches_current_era(
    current: FormEvidence,
    positions: Sequence[str],
    by_position: dict[str, FormEvidence | None],
    jump_positions: set[str],
    position: str,
    form_key: str | None,
    *,
    temporal_scope: TemporalScope | None,
    current_jump_barrier: str | None,
    current_age_barrier: str | None,
    form_boundary: str | None,
) -> bool:
    if (current_jump_barrier is not None and position < current_jump_barrier) or (
        temporal_scope in {"state_change", "episodic"}
        and form_boundary is not None
        and position < form_boundary
    ):
        return False
    index = bisect_right(positions, position) - 1
    prev_pos = positions[max(0, index)]
    previous = by_position[prev_pos]
    post_jump_fact = (
        current_jump_barrier is not None
        and position >= current_jump_barrier
        and prev_pos in jump_positions
        and (form_key is None or form_key == current.form_key)
    )
    explicit_era = post_jump_fact or (
        form_key is not None
        and form_key == current.form_key
        and current.family == "human"
        and form_key in _HUMAN_ERA_FORM_KEYS
        and form_key != LEGACY_HUMAN_FORM_KEY
    )
    if explicit_era:
        return True
    if (current_age_barrier is not None and position < current_age_barrier) or (
        form_key is None
        and form_boundary is not None
        and position < form_boundary
        and (index < 0 or previous is None)
    ):
        return False
    if previous is None or not previous.compatible_with(current):
        return False
    if form_key is not None and form_key != current.form_key and not (
        current.family == "human" and (
            form_key in {previous.form_key, LEGACY_HUMAN_FORM_KEY}
            or (current.age_band is not None and form_key == build_form_key("human", "human", current.age_band))
        )
    ):
        return False
    return True


def _part_facet_sort_key(part: VisualPart) -> int:
    if len(part.slots) != 1 or part.slots[0] not in _ALL_FACETS_BY_SLOT:
        return 0
    facets = _slot_facets(part.slots[0], part, temporal_scope="permanent", operation=part.operation)
    return min((_FACET_SORT_ORDER.get(f, 0) for f in facets), default=0)


@dataclass(frozen=True, slots=True)
class VisualPart:
    slots: tuple[VisualSlot, ...]
    description_en: str
    origin: Literal["source_fact", "design_assumption"]
    fact_ids: tuple[str, ...] = ()
    assumption_ru: str | None = None
    temporal_scope: TemporalScope | None = None
    operation: FactOperation = "set"


@dataclass(frozen=True, slots=True)
class FormEvidence:
    form_key: str
    family: FormFamily | None
    age_band: AgeBand | None
    known_at: str
    form_class_en: str | None = None
    delta_years: int | None = None

    def compatible_with(self, other: FormEvidence) -> bool:
        if self.family is None or self.family != other.family:
            return False
        if self.age_band is not None and other.age_band is not None and self.age_band != other.age_band:
            return False
        if self.form_key == other.form_key:
            return True
        return self.family == "human" and (
            self.age_band is None or other.age_band is None
            or self.form_key in _HUMAN_ERA_FORM_KEYS or other.form_key in _HUMAN_ERA_FORM_KEYS
        )


def format_form_label(
    family: str | None,
    form_class_en: str | None = None,
    age_band: str | None = None,
) -> str | None:
    """Build a human-readable form label from family, English form class, and age band."""
    fam = (family or "").strip()
    cls = (form_class_en or "").strip()
    age = (age_band or "").strip()
    desc = cls or fam
    if age and desc:
        desc = f"{desc}, {age}"
    elif age:
        desc = age
    if desc and fam and fam != desc and not desc.startswith(f"{fam},"):
        desc = f"{fam}: {desc}"
    return desc or None


@dataclass(frozen=True, slots=True)
class CharacterCard:
    form: FormEvidence
    parts: tuple[VisualPart, ...]


@dataclass(frozen=True, slots=True)
class ResolvedAppearance:
    parts: tuple[VisualPart, ...]
    form_key: str | None = None
    form_label: str | None = None

    @property
    def visual_anchor_en(self) -> str:
        return compose_visual_anchor_en(part.description_en for part in self.parts)


def compose_visual_anchor_en(descriptions: Iterable[str]) -> str:
    """Join visual descriptions without carrying list-ending punctuation into each part."""
    parts = (description.strip().rstrip(".,; ") for description in descriptions)
    anchor = ", ".join(part for part in parts if part)
    return anchor + "." if anchor and anchor[-1] not in ".!?" else anchor


def _infer_post_jump_age_band(pre_age: AgeBand, delta_years: int) -> AgeBand | None:
    if pre_age == "infant":
        if delta_years >= 18:
            return "adult"
        if delta_years >= 13:
            return "adolescent"
        if delta_years >= 5:
            return "child"
        return None
    if pre_age == "child":
        if delta_years >= 14:
            return "adult"
        if delta_years >= 8:
            return "adolescent"
        return None
    if pre_age == "adolescent":
        if delta_years >= 6:
            return "adult"
        return None
    return None


def resolve_character_appearance(
    forms: Sequence[FormEvidence],
    cards: Sequence[CharacterCard],
    facts: Sequence[tuple[str, str | None, VisualPart]],
    *,
    event_position: str,
) -> ResolvedAppearance:
    by_position: dict[str, FormEvidence | None] = {}
    jump_positions: set[str] = set()
    jump_delta_by_pos: dict[str, int] = {}
    for form in forms:
        if form.known_at > event_position:
            continue
        is_jump = form.family is None and form.form_key == TIME_JUMP_FORM_KEY
        if is_jump:
            jump_positions.add(form.known_at)
            if form.delta_years is not None:
                prev_delta = jump_delta_by_pos.get(form.known_at)
                jump_delta_by_pos[form.known_at] = (
                    form.delta_years if prev_delta is None else max(prev_delta, form.delta_years)
                )
        if form.known_at not in by_position:
            by_position[form.known_at] = form
            continue
        previous = by_position[form.known_at]
        if previous is None:
            continue
        prev_is_jump = previous.family is None and previous.form_key == TIME_JUMP_FORM_KEY
        if is_jump and prev_is_jump:
            if previous.delta_years is None and form.delta_years is not None:
                by_position[form.known_at] = form
            continue
        if form.family is None and not is_jump:
            continue
        if previous.family is None and not prev_is_jump:
            by_position[form.known_at] = form
            continue
        if not previous.compatible_with(form):
            by_position[form.known_at] = None
        elif previous.age_band is None or (
            previous.form_class_en is None and form.form_class_en is not None
        ):
            by_position[form.known_at] = replace(
                previous,
                form_key=form.form_key if previous.age_band is None and form.age_band is not None else previous.form_key,
                age_band=previous.age_band or form.age_band,
                form_class_en=previous.form_class_en or form.form_class_en,
            )
    raw_positions = sorted(by_position)
    positions: list[str] = []
    has_valid_form = False
    for position in raw_positions:
        form = by_position[position]
        if form is not None and form.family is not None:
            has_valid_form = True
            positions.append(position)
        elif form is not None and form.family is None and position not in jump_positions and has_valid_form:
            del by_position[position]
        else:
            positions.append(position)
    known_human_age: AgeBand | None = None
    known_human_key: str | None = None
    known_human_class: str | None = None
    jump_barrier: str | None = None
    age_barrier: str | None = None
    known_classes: dict[str, str] = {}
    barriers_at: dict[str, tuple[str | None, str | None]] = {}
    for position in positions:
        form = by_position[position]
        if form is None or form.family is None:
            if position in jump_positions and known_human_age != "adult":
                delta = jump_delta_by_pos.get(position)
                inferred_age = (
                    _infer_post_jump_age_band(known_human_age, delta)
                    if known_human_age is not None and delta is not None
                    else None
                )
                jump_barrier = position
                if inferred_age is not None:
                    inferred_key = build_form_key("human", "human", inferred_age)
                    known_human_age, known_human_key, known_human_class = inferred_age, inferred_key, None
                    by_position[position] = FormEvidence(inferred_key, "human", inferred_age, position)
                else:
                    known_human_age = known_human_key = known_human_class = None
                barriers_at[position] = (jump_barrier, age_barrier)
            else:
                barriers_at[position] = (None, None)
            continue
        if form.family == "human":
            if form.age_band is not None:
                if known_human_age is not None and form.age_band != known_human_age:
                    known_human_class = None
                    age_barrier = position
                known_human_age, known_human_key = form.age_band, form.form_key
                known_human_class = form.form_class_en or known_human_class
                barriers_at[position] = (jump_barrier, age_barrier)
            else:
                new_age = known_human_age
                new_key = known_human_key if known_human_age is not None and known_human_key else form.form_key
                known_human_class = form.form_class_en or known_human_class
                new_class = form.form_class_en or known_human_class
                if new_age != form.age_band or new_key != form.form_key or new_class != form.form_class_en:
                    by_position[position] = replace(form, form_key=new_key, age_band=new_age, form_class_en=new_class)
                barriers_at[position] = (jump_barrier, age_barrier)
        else:
            if form.form_class_en:
                known_classes[form.form_key] = form.form_class_en
            new_class = form.form_class_en or known_classes.get(form.form_key)
            if new_class != form.form_class_en:
                by_position[position] = replace(form, form_class_en=new_class)
            barriers_at[position] = (None, None)
    current = by_position[positions[-1]] if positions else None
    current_jump_barrier, current_age_barrier = barriers_at[positions[-1]] if positions else (None, None)
    card_barrier = max((b for b in (current_jump_barrier, current_age_barrier) if b is not None), default=None)

    form_boundary: str | None = None
    if current is not None and current.family is not None:
        run_start = positions[-1]
        for pos in reversed(positions[:-1]):
            prev_form = by_position[pos]
            if prev_form is None or not prev_form.compatible_with(current):
                form_boundary = run_start
                break
            run_start = pos

    compatible_cards = [
        c for c in cards
        if current is not None and c.form.compatible_with(current) and c.form.known_at <= event_position
        and (card_barrier is None or c.form.known_at >= card_barrier)
    ]
    card = max(
        compatible_cards,
        key=lambda c: (current is not None and c.form.age_band == current.age_band, current is not None and c.form.form_key == current.form_key, c.form.known_at),
    ) if compatible_cards else None
    card_facts = {part.fact_ids: part for part in card.parts if part.fact_ids} if card else {}

    def _mark_slots(
        target_slots: set[VisualSlot],
        target_facets: dict[VisualSlot, set[str]],
        slots: tuple[VisualSlot, ...],
        faceted_slot: VisualSlot | None,
        facets: frozenset[str],
    ) -> None:
        target_slots.update(slots)
        if faceted_slot is not None:
            target_facets.setdefault(faceted_slot, set()).update(facets)
        else:
            for slot in slots:
                if slot in _ALL_FACETS_BY_SLOT:
                    target_facets.setdefault(slot, set()).update(_ALL_FACETS_BY_SLOT[slot])

    occupied: set[VisualSlot] = set()
    slot_facets: dict[VisualSlot, set[str]] = {}
    locked_slots: set[VisualSlot] = set()
    locked_facets: dict[VisualSlot, set[str]] = {}
    pre_barrier_cleared: set[VisualSlot] = set()
    accepted: list[_AcceptedFact] = []
    for position, form_key, part in sorted(facts, key=lambda fact: (fact[0], fact[2].fact_ids), reverse=True):
        if position > event_position:
            continue
        effective = card_facts.get(part.fact_ids, part) if part.operation != "clear" else part
        faceted_slot = part.slots[0] if len(part.slots) == 1 and part.slots[0] in _ALL_FACETS_BY_SLOT else None
        facets = (
            _slot_facets(faceted_slot, effective, temporal_scope=part.temporal_scope, operation=part.operation)
            if faceted_slot is not None
            else frozenset()
        )
        if current is None or current.family is None:
            if form_key is not None or (positions and position < positions[-1]):
                continue
        elif not _fact_matches_current_era(
            current, positions, by_position, jump_positions, position, form_key,
            temporal_scope=part.temporal_scope,
            current_jump_barrier=current_jump_barrier,
            current_age_barrier=current_age_barrier,
            form_boundary=form_boundary,
        ):
            if part.operation == "clear":
                if (
                    part.temporal_scope != "episodic"
                    and _is_human_source_fact(current, positions, by_position, position, form_key)
                ):
                    pre_barrier_cleared.update(_INDELIBLE_SLOTS.intersection(part.slots))
                continue
            if pre_barrier_cleared.intersection(part.slots) or not _is_indelible_human_fact(
                current, positions, by_position, position, form_key, effective,
                temporal_scope=part.temporal_scope, operation=part.operation,
            ):
                continue

        if part.operation == "clear":
            _mark_slots(occupied, slot_facets, part.slots, faceted_slot, facets)
            _mark_slots(locked_slots, locked_facets, part.slots, faceted_slot, facets)
            continue

        collides = (
            bool(slot_facets.get(faceted_slot, set()) & facets)
            if faceted_slot is not None
            else bool(occupied.intersection(part.slots))
        )
        if not collides:
            _mark_slots(occupied, slot_facets, part.slots, faceted_slot, facets)
            if part.temporal_scope != "permanent":
                _mark_slots(locked_slots, locked_facets, part.slots, faceted_slot, facets)
            accepted.append(_AcceptedFact(faceted_slot, facets, effective, part.temporal_scope))
            continue

        if part.temporal_scope != "permanent":
            _mark_slots(locked_slots, locked_facets, part.slots, faceted_slot, facets)
            continue

        if faceted_slot is not None:
            if locked_facets.get(faceted_slot, set()) & facets:
                continue
            colliding = [
                rec for rec in accepted
                if faceted_slot in rec.part.slots
                and (rec.faceted_slot != faceted_slot or bool(rec.facets & facets))
            ]
            if not colliding or any(
                rec.temporal_scope != "permanent"
                or rec.faceted_slot != faceted_slot
                or not (rec.facets <= facets)
                or not _should_prefer_earlier_permanent(
                    slot=faceted_slot,
                    earlier_text=effective.description_en,
                    later_text=rec.part.description_en,
                    earlier_facets=facets,
                    later_facets=rec.facets,
                )
                for rec in colliding
            ):
                continue
        else:
            if locked_slots.intersection(part.slots):
                continue
            part_slots_set = set(part.slots)
            colliding = [rec for rec in accepted if part_slots_set.intersection(rec.part.slots)]
            if (
                len(colliding) != 1
                or colliding[0].temporal_scope != "permanent"
                or colliding[0].part.slots != part.slots
                or not _should_prefer_earlier_permanent(
                    slot=part.slots[0],
                    earlier_text=effective.description_en,
                    later_text=colliding[0].part.description_en,
                    earlier_facets=frozenset(),
                    later_facets=frozenset(),
                )
            ):
                continue

        colliding_ids = {id(rec) for rec in colliding}
        accepted = [rec for rec in accepted if id(rec) not in colliding_ids]
        accepted.append(_AcceptedFact(faceted_slot, facets, effective, part.temporal_scope))
        _mark_slots(occupied, slot_facets, part.slots, faceted_slot, facets)

    resolved: list[VisualPart] = [rec.part for rec in accepted]

    if card is not None:
        suppressed_design_slots = occupied | BASIC_CLOTHING_SLOTS
        resolved.extend(
            part for part in card.parts
            if part.origin == "design_assumption"
            and not suppressed_design_slots.intersection(part.slots)
        )
    resolved.sort(key=lambda part: (
        min(VISUAL_SLOT_ORDER.index(slot) for slot in part.slots),
        _part_facet_sort_key(part),
    ))
    chosen_form = (
        card.form
        if card is not None
        else (current if current is not None and current.family is not None else None)
    )
    resolved_form_key = chosen_form.form_key if chosen_form is not None else None
    resolved_form_label = (
        format_form_label(
            chosen_form.family,
            chosen_form.form_class_en or (current.form_class_en if current is not None else None),
            chosen_form.age_band or (current.age_band if current is not None else None),
        )
        if chosen_form is not None
        else None
    )
    return ResolvedAppearance(
        tuple(resolved),
        form_key=resolved_form_key,
        form_label=resolved_form_label,
    )
