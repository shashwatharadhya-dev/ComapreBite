# CompareBite – Google Stitch UI Design Prompt

## 1. Short Project Summary
**CompareBite** is an AI-powered, RAG-based Restaurant Comparison Assistant that compares two restaurants side by side using real customer reviews from a fixed Zomato dataset (`ManikaSaini/zomato-restaurant-recommendation`).

## 2. UI Design Direction
- **Theme:** Premium cinematic food-tech aesthetic.
- **Palette:** Deep charcoal/obsidian background (`#0D0F12`), elevated dark cards (`#16191F`), warm amber/orange accents (`#F59E0B` / `#EA580C`), cream/white primary text (`#F8FAFC`), muted slate secondary text (`#94A3B8`).
- **Typography:** Modern editorial display serif or bold geometric sans for headlines, clean sans-serif for body/cards, monospace badges for `review_id` and ratings.
- **Layout:** Single-page responsive application (desktop, tablet, mobile) with zero login/signup/admin pages.

---

## 3. Complete Google Stitch Prompt (Ready to Copy)

```text
Design a single-page, responsive web application UI for "CompareBite – AI-Powered Restaurant Comparison Using Customer Reviews". Use a premium, cinematic food-tech aesthetic with a deep charcoal/black background (#0D0F12), elevated dark slate cards (#16191F), warm amber/orange accents (#F59E0B), and crisp cream/white typography (#F8FAFC). No login, signup, or admin pages.

1. NAVIGATION BAR:
Minimal top bar with the CompareBite amber flame/fork logo, brand name "CompareBite", short tagline "Evidence-Based Restaurant Comparisons", and a subtle "About Dataset" link.

2. CINEMATIC HERO SECTION:
Full-width atmospheric dark food-photography backdrop with a subtle gradient overlay. Bold headline: "Every restaurant has a story. Compare before you choose." Subheadline explaining that CompareBite analyzes real customer reviews from the Zomato dataset across Food Quality, Service, Ambience, and Value for Money.

3. RESTAURANT COMPARISON SEARCH:
Prominent centered search bar with a search icon, placeholder "Compare Mane Thindi and Bengaluru Coffee House for breakfast...", and a glowing amber "Compare Restaurants" button. Below the search bar, display clickable example prompt pills:
- "Compare Mane Thindi and Bengaluru Coffee House for breakfast."
- "Which restaurant offers better value for money?"
- "Compare their food quality and customer service."

4. SIDE-BY-SIDE RESTAURANT CARDS (Example Result):
Two prominent side-by-side cards for Restaurant A and Restaurant B. Each card displays ONLY actual backend metadata fields:
- Restaurant Name (`name`), Location (`location`), Cuisines (`cuisines`), Restaurant Type (`rest_type`)
- Overall Rating (`rating` out of 5, or "Not available"), Votes (`votes`), Approx. Cost for Two (`cost_for_two`, or "Not available"), Usable Reviews Count (`usable_review_count`)
- If `usable_review_count < 5`, display a prominent amber warning banner: "Insufficient review evidence (< 5 usable reviews) — a winner cannot be declared."
- Keep any decorative restaurant imagery clearly separate from review data.

5. FOUR COMPARISON CATEGORIES:
A 2x2 grid of visually distinct comparison cards for:
1. Food Quality
2. Service
3. Ambience
4. Value for Money
Each card shows Restaurant A vs. Restaurant B evidence summaries grounded in retrieved reviews. If evidence is missing for an aspect, display "Insufficient evidence" clearly.

6. CUSTOMER REVIEW EVIDENCE ("What Customers Actually Said"):
Dedicated section with verbatim customer review cards, visually distinct from AI summaries. Each review card shows:
- Restaurant Name
- Verbatim review excerpt (`review_text`)
- Monospace `review_id` badge (e.g., `rest_00001_rev_001`)
- Customer `review_rating` (e.g., `Rated 4.0`)
- Aspect tag (Food / Service / Ambience / Value)

7. FINAL AI CONCLUSION:
Distinct highlighted card with warm amber border showing:
- Overall comparison summary, strengths & weaknesses of both restaurants, and evidence limitations.
- Never force a winner. When evidence is insufficient or tied, display: "There is not enough reliable review evidence to declare a winner."

8. ALTERNATIVE UI STATES:
Include clean, non-crashing UI states for:
- Loading state (amber shimmer/spinner: "Retrieving customer reviews & analyzing...")
- Restaurant not found / Ambiguous restaurant name (location disambiguation prompt)
- No matching reviews / Insufficient review evidence warning
- API or guardrail error banner

9. FOOTER:
Minimal footer: "CompareBite – AI-Powered Restaurant Comparison Assistant. Insights are generated exclusively from the supplied Zomato dataset."
```

---

## 4. Page Section Descriptions
- **Navbar:** Brand identity and dataset scope indicator.
- **Hero & Search:** Primary interaction; natural-language input + clickable example pills.
- **Restaurant Cards:** Side-by-side metadata comparison (`name`, `location`, `cuisines`, `rest_type`, `rating`, `votes`, `cost_for_two`, `usable_review_count`).
- **4-Aspect Grid:** Food Quality, Service, Ambience, Value for Money.
- **Evidence Feed:** Verbatim quotes with `review_id` and `review_rating` (never mixed with AI summaries).
- **Conclusion Card:** Balanced synthesis respecting the `< 5` usable-review guardrail.

## 5. Actual Backend Response Fields
- **Metadata (`retrieval["restaurant_a" | "restaurant_b"]["metadata"]`):** `restaurant_id`, `name`, `location`, `cuisines`, `rest_type`, `rating`, `votes`, `cost_for_two`, `usable_review_count`.
- **Evidence (`retrieval[...]["evidence"][aspect]`):** `review_id`, `restaurant_id`, `review_rating`, `review_text`, `distance`.
- **LLM & Guardrails (`compare_restaurants()`):** `analysis` (str), `guardrail` (`allowed`/`valid`, `reason`, `message`/`answer`).

## 6. UI States & Edge Cases
- Loading spinner, missing restaurant, ambiguous multi-branch name, `< 5` usable reviews warning, `"Insufficient evidence"` per aspect, and guardrail/API error banners.

## 7. Responsive Design Requirements
- **Desktop:** 2-column restaurant cards, 2x2 aspect grid, 2-column review evidence feed.
- **Tablet/Mobile:** Stacked single-column cards, touch-friendly search bar and example pills.
