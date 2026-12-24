import numpy as np

import mentioned_depicted as md


def _entities():
    return [
        {"id": "wikidata:Q11459", "name": "Serena Williams", "kind": "person", "aliases": ["Serena"]},
        {"id": "wikidata:Q16194286", "name": "Jim Downey", "kind": "person", "aliases": []},
        {"id": "wikidata:Q202326", "name": "Silicon Valley", "kind": "work", "aliases": []},
        {"id": "wikidata:Q431289", "name": "HBO", "kind": "brand", "aliases": []},
        {"id": "wikidata:Q999", "name": "Earth", "kind": "work", "aliases": []},
    ]


def test_mentioned_entities_separated_from_depicted_when_caption_names_other_person():
    entities = _entities()
    # Full image read the Impact caption "Serena Williams", giving Serena Williams a high full score,
    # while masking the caption collapses Serena Williams and leaves the depicted person ahead.
    full = np.array([0.36, 0.28, 0.10, 0.08, 0.05], dtype=np.float32)
    masked = np.array([0.04, 0.30, 0.09, 0.07, 0.04], dtype=np.float32)
    res = md.split_mentioned_depicted(
        full,
        entities,
        ocr_text="Serena Williams? The forward deployed engineer? Earth",
        masked_scores=masked,
        top_k=3,
    )
    mentioned_names = [m["name"] for m in res["mentioned_entities"]]
    depicted_names = [d["name"] for d in res["depicted_entities"]]
    assert "Serena Williams" in mentioned_names
    assert "Earth" not in mentioned_names  # generic stopword blocked
    assert "Serena Williams" not in depicted_names
    assert depicted_names[0] == "Jim Downey"


def test_ocr_never_boosts_person_even_without_masked_scores():
    entities = _entities()
    full = np.array([0.15, 0.29, 0.10, 0.08, 0.05], dtype=np.float32)
    res = md.split_mentioned_depicted(full, entities, ocr_text="Serena Williams", masked_scores=None, top_k=2)
    assert [m["name"] for m in res["mentioned_entities"]] == ["Serena Williams"]
    assert res["depicted_entities"][0]["name"] == "Jim Downey"
    assert res["depicted_entities"][1]["score"] == full[0]


def test_ocr_may_reinforce_work_title_while_still_recording_mention():
    entities = _entities()
    full = np.array([0.10, 0.12, 0.22, 0.11, 0.05], dtype=np.float32)
    masked = np.array([0.10, 0.12, 0.21, 0.11, 0.05], dtype=np.float32)
    res = md.split_mentioned_depicted(
        full,
        entities,
        ocr_text="Silicon Valley",
        masked_scores=masked,
        top_k=2,
        ocr_work_boost=0.05,
    )
    assert [m["name"] for m in res["mentioned_entities"]] == ["Silicon Valley"]
    assert res["depicted_entities"][0]["name"] == "Silicon Valley"
    assert res["depicted_entities"][0]["score"] > full[2]


def test_mask_caption_bands_fills_top_bottom_and_preserves_middle():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[25:75, :] = 120
    img[:10, :] = 255
    img[90:, :] = 255
    masked = md.mask_caption_bands(img, top_frac=0.20, bottom_frac=0.18)
    assert int(masked[5, 50, 0]) == 120
    assert int(masked[95, 50, 0]) == 120
    assert int(masked[50, 50, 0]) == 120
