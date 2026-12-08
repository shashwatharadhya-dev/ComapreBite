"""Unit tests for Phase 1: Data Loading and Cleaning."""

import pandas as pd
from src.data_loader import clean_cost, clean_dataset, clean_rate, normalize_name, parse_reviews_list


def test_normalize_name() -> None:
    assert normalize_name("  Mane   Thindi  ") == "mane thindi"
    assert normalize_name("Bengaluru Coffee House") == "bengaluru coffee house"


def test_clean_rate() -> None:
    assert clean_rate("4.1/5") == 4.1
    assert clean_rate("3.8 /5") == 3.8
    assert clean_rate("NEW") is None
    assert clean_rate("-") is None
    assert clean_rate("6.5/5") is None
    assert clean_rate(None) is None


def test_clean_cost() -> None:
    assert clean_cost("800") == 800
    assert clean_cost("1,200") == 1200
    assert clean_cost(None) is None
    assert clean_cost("invalid") is None


def test_parse_reviews_list() -> None:
    raw = "[('Rated 4.0', 'RATED\\n  Great dosa!'), ('Rated 4.0', 'RATED\\n  ')]"
    parsed = parse_reviews_list(raw)
    assert len(parsed) == 1
    assert parsed[0] == (4.0, "Great dosa!")


def test_clean_dataset_deduplicates_and_extracts_reviews() -> None:
    sample = pd.DataFrame(
        [
            {
                "name": "  Mane  Thindi ",
                "location": "Jayanagar",
                "address": "Jayanagar 4th Block",
                "cuisines": "South Indian",
                "rest_type": "Quick Bites",
                "rate": "4.2/5",
                "votes": 150,
                "approx_cost(for two people)": "200",
                "dish_liked": None,
                "online_order": "No",
                "book_table": "No",
                "reviews_list": "[('Rated 4.0', 'RATED\\n  Good dosa')]",
            },
            {
                "name": "Mane Thindi",
                "location": "Jayanagar",
                "address": "Jayanagar 4th Block",
                "cuisines": "South Indian",
                "rest_type": "Quick Bites",
                "rate": "4.2/5",
                "votes": 150,
                "approx_cost(for two people)": "200",
                "dish_liked": None,
                "online_order": "No",
                "book_table": "No",
                "reviews_list": "[]",
            },
        ]
    )
    restaurants_df, reviews_df, summary = clean_dataset(sample)
    assert len(restaurants_df) == 1
    assert restaurants_df.iloc[0]["name"] == "Mane Thindi"
    assert restaurants_df.iloc[0]["rating"] == 4.2
    assert restaurants_df.iloc[0]["cost_for_two"] == 200
    assert restaurants_df.iloc[0]["usable_review_count"] == 1
    assert len(reviews_df) == 1
    assert reviews_df.iloc[0]["review_text"] == "Good dosa"
    assert summary["total_usable_reviews"] == 1
