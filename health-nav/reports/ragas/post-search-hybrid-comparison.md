# PeerLiv Search Comparison Report

- Run ID: `post-search-compare-3f16bc39`
- Generated: `2026-04-21T15:42:11.613964+00:00`
- Benchmark: `evals/ragas_cases/post_search_comparison_queries.json`
- API base: `http://localhost:5169`
- Qdrant collection: `peerliv_posts_semantic_dev`
- Top K: `5`
- Hybrid fetch K: `10`
- Hybrid strategy: `reciprocal_rank_fusion` (rrfK=60, currentWeight=1.0, qdrantWeight=1.0)

## Summary

- `caseCount`: 7
- `currentNoResult`: 0
- `qdrantNoResult`: 0
- `hybridNoResult`: 0
- `semanticGainCandidates`: 0
- `falsePositiveCandidates`: 1
- `hybridFalsePositiveCandidates`: 1
- `reviewNeeded`: 6
- `bothGood`: 0
- `bothWeak`: 1
- `qdrantBetter`: 0
- `currentBetter`: 0
- `hybridBetter`: 0
- `mixed`: 0

## Cases

### blood_sugar_diet: Blood sugar and diet

- Query: `blood sugar and diet`
- Community: `all`
- Suggested annotation: `review_needed`
- Flags: `weak_semantic_score, hybrid_contains_consensus_results, weak_hybrid_consensus, overlap_found, current_unique_results`
- Overlap count: `9`

| Rank | Current search | Qdrant semantic | Hybrid merged |
|---:|---|---|---|
| 1 | `45`<br>Why does my blood sugar spike even when I eat healthy<br><small>Diabetes</small> | `45` score=0.5183<br>Why does my blood sugar spike even when I eat healthy<br><small>Diabetes</small> | `45` hybrid=0.0328 source=both currentRank=1 qdrantRank=1<br>Why does my blood sugar spike even when I eat healthy<br><small>Diabetes</small> |
| 2 | `48`<br>Walking after meals changed my sugar numbers completely<br><small>Diabetes</small> | `64` score=0.4834<br>Found out my HbA1c dropped from 8.1 to 6.4 in 4 months<br><small>Diabetes</small> | `48` hybrid=0.0320 source=both currentRank=2 qdrantRank=3<br>Walking after meals changed my sugar numbers completely<br><small>Diabetes</small> |
| 3 | `64`<br>Found out my HbA1c dropped from 8.1 to 6.4 in 4 months<br><small>Diabetes</small> | `48` score=0.4450<br>Walking after meals changed my sugar numbers completely<br><small>Diabetes</small> | `64` hybrid=0.0320 source=both currentRank=3 qdrantRank=2<br>Found out my HbA1c dropped from 8.1 to 6.4 in 4 months<br><small>Diabetes</small> |
| 4 | `65`<br>CGM sensor vs regular glucometer - is the continuous monitor worth the cost<br><small>Diabetes</small> | `44` score=0.4394<br>Diagnosed Type 2 at 38, scared and confused<br><small>Diabetes</small> | `44` hybrid=0.0310 source=both currentRank=5 qdrantRank=4<br>Diagnosed Type 2 at 38, scared and confused<br><small>Diabetes</small> |
| 5 | `44`<br>Diagnosed Type 2 at 38, scared and confused<br><small>Diabetes</small> | `49` score=0.4241<br>Diabetes burnout is real and nobody talks about it<br><small>Diabetes</small> | `65` hybrid=0.0306 source=both currentRank=4 qdrantRank=7<br>CGM sensor vs regular glucometer - is the continuous monitor worth the cost<br><small>Diabetes</small> |

### blood_sugar_after_meals_diabetes: Blood sugar after meals in diabetes

- Query: `Find posts from people managing blood sugar spikes after meals`
- Community: `diabetes`
- Suggested annotation: `review_needed`
- Flags: `weak_semantic_score, hybrid_contains_consensus_results, weak_hybrid_consensus, overlap_found`
- Overlap count: `8`

| Rank | Current search | Qdrant semantic | Hybrid merged |
|---:|---|---|---|
| 1 | `45`<br>Why does my blood sugar spike even when I eat healthy<br><small>Diabetes</small> | `45` score=0.5926<br>Why does my blood sugar spike even when I eat healthy<br><small>Diabetes</small> | `45` hybrid=0.0328 source=both currentRank=1 qdrantRank=1<br>Why does my blood sugar spike even when I eat healthy<br><small>Diabetes</small> |
| 2 | `48`<br>Walking after meals changed my sugar numbers completely<br><small>Diabetes</small> | `48` score=0.5565<br>Walking after meals changed my sugar numbers completely<br><small>Diabetes</small> | `48` hybrid=0.0323 source=both currentRank=2 qdrantRank=2<br>Walking after meals changed my sugar numbers completely<br><small>Diabetes</small> |
| 3 | `64`<br>Found out my HbA1c dropped from 8.1 to 6.4 in 4 months<br><small>Diabetes</small> | `64` score=0.5272<br>Found out my HbA1c dropped from 8.1 to 6.4 in 4 months<br><small>Diabetes</small> | `64` hybrid=0.0317 source=both currentRank=3 qdrantRank=3<br>Found out my HbA1c dropped from 8.1 to 6.4 in 4 months<br><small>Diabetes</small> |
| 4 | `65`<br>CGM sensor vs regular glucometer - is the continuous monitor worth the cost<br><small>Diabetes</small> | `49` score=0.4937<br>Diabetes burnout is real and nobody talks about it<br><small>Diabetes</small> | `49` hybrid=0.0308 source=both currentRank=6 qdrantRank=4<br>Diabetes burnout is real and nobody talks about it<br><small>Diabetes</small> |
| 5 | `44`<br>Diagnosed Type 2 at 38, scared and confused<br><small>Diabetes</small> | `47` score=0.4785<br>How do you explain diabetes to your family without them overreacting<br><small>Diabetes</small> | `65` hybrid=0.0306 source=both currentRank=4 qdrantRank=7<br>CGM sensor vs regular glucometer - is the continuous monitor worth the cost<br><small>Diabetes</small> |

### sleep_issues: Sleep issues

- Query: `sleep issues`
- Community: `all`
- Suggested annotation: `review_needed`
- Flags: `weak_semantic_score, hybrid_contains_consensus_results, weak_hybrid_consensus, overlap_found`
- Overlap count: `7`

| Rank | Current search | Qdrant semantic | Hybrid merged |
|---:|---|---|---|
| 1 | `52`<br>Cannot sleep without my phone and I know its a problem<br><small>Mental Wellness</small> | `52` score=0.4659<br>Cannot sleep without my phone and I know its a problem<br><small>Mental Wellness</small> | `52` hybrid=0.0328 source=both currentRank=1 qdrantRank=1<br>Cannot sleep without my phone and I know its a problem<br><small>Mental Wellness</small> |
| 2 | `46`<br>Metformin stomach issues - does it ever get better<br><small>Diabetes</small> | `50` score=0.3429<br>Work anxiety has gotten so bad I dread Monday mornings<br><small>Mental Wellness</small> | `50` hybrid=0.0318 source=both currentRank=4 qdrantRank=2<br>Work anxiety has gotten so bad I dread Monday mornings<br><small>Mental Wellness</small> |
| 3 | `54`<br>Lost interest in things I used to enjoy<br><small>Mental Wellness</small> | `66` score=0.3355<br>Meditation apps feel like another thing on my to do list<br><small>Mental Wellness</small> | `54` hybrid=0.0313 source=both currentRank=3 qdrantRank=5<br>Lost interest in things I used to enjoy<br><small>Mental Wellness</small> |
| 4 | `50`<br>Work anxiety has gotten so bad I dread Monday mornings<br><small>Mental Wellness</small> | `67` score=0.3304<br>Is it normal to feel worse after starting antidepressants<br><small>Mental Wellness</small> | `67` hybrid=0.0308 source=both currentRank=6 qdrantRank=4<br>Is it normal to feel worse after starting antidepressants<br><small>Mental Wellness</small> |
| 5 | `56`<br>The fatigue from hypothyroidism is not normal tired<br><small>Thyroid</small> | `54` score=0.3205<br>Lost interest in things I used to enjoy<br><small>Mental Wellness</small> | `46` hybrid=0.0306 source=both currentRank=2 qdrantRank=9<br>Metformin stomach issues - does it ever get better<br><small>Diabetes</small> |

### thyroid_tiredness: Thyroid tiredness

- Query: `thyroid tiredness`
- Community: `thyroid`
- Suggested annotation: `review_needed`
- Flags: `weak_semantic_score, hybrid_contains_consensus_results, weak_hybrid_consensus, overlap_found`
- Overlap count: `8`

| Rank | Current search | Qdrant semantic | Hybrid merged |
|---:|---|---|---|
| 1 | `56`<br>The fatigue from hypothyroidism is not normal tired<br><small>Thyroid</small> | `56` score=0.6347<br>The fatigue from hypothyroidism is not normal tired<br><small>Thyroid</small> | `56` hybrid=0.0328 source=both currentRank=1 qdrantRank=1<br>The fatigue from hypothyroidism is not normal tired<br><small>Thyroid</small> |
| 2 | `59`<br>Diagnosed with Hashimotos - is it different from regular hypothyroidism<br><small>Thyroid</small> | `61` score=0.5562<br>Thyroid brain fog is making me terrible at my job<br><small>Thyroid</small> | `61` hybrid=0.0320 source=both currentRank=3 qdrantRank=2<br>Thyroid brain fog is making me terrible at my job<br><small>Thyroid</small> |
| 3 | `61`<br>Thyroid brain fog is making me terrible at my job<br><small>Thyroid</small> | `57` score=0.5223<br>Gained 12 kgs in 6 months before anyone thought to check my thyroid<br><small>Thyroid</small> | `68` hybrid=0.0312 source=both currentRank=4 qdrantRank=4<br>How often should thyroid levels be tested<br><small>Thyroid</small> |
| 4 | `68`<br>How often should thyroid levels be tested<br><small>Thyroid</small> | `68` score=0.4546<br>How often should thyroid levels be tested<br><small>Thyroid</small> | `59` hybrid=0.0308 source=both currentRank=2 qdrantRank=8<br>Diagnosed with Hashimotos - is it different from regular hypothyroidism<br><small>Thyroid</small> |
| 5 | `69`<br>Thyroid and hair fall - what actually helps<br><small>Thyroid</small> | `58` score=0.4439<br>Does it matter when you take your thyroid medication<br><small>Thyroid</small> | `57` hybrid=0.0308 source=both currentRank=7 qdrantRank=3<br>Gained 12 kgs in 6 months before anyone thought to check my thyroid<br><small>Thyroid</small> |

### pcos_hair_fall: PCOS hair fall

- Query: `PCOS hair fall`
- Community: `pcos`
- Suggested annotation: `review_needed`
- Flags: `weak_semantic_score, hybrid_contains_consensus_results, weak_hybrid_consensus, overlap_found`
- Overlap count: `8`

| Rank | Current search | Qdrant semantic | Hybrid merged |
|---:|---|---|---|
| 1 | `40`<br>Hair thinning is the worst part of PCOS for me<br><small>PCOS</small> | `40` score=0.6747<br>Hair thinning is the worst part of PCOS for me<br><small>PCOS</small> | `40` hybrid=0.0328 source=both currentRank=1 qdrantRank=1<br>Hair thinning is the worst part of PCOS for me<br><small>PCOS</small> |
| 2 | `63`<br>My gynaecologist put me on birth control pills for PCOS and I have mixed feelings<br><small>PCOS</small> | `43` score=0.5193<br>Cystic acne from PCOS ruining my confidence<br><small>PCOS</small> | `43` hybrid=0.0320 source=both currentRank=3 qdrantRank=2<br>Cystic acne from PCOS ruining my confidence<br><small>PCOS</small> |
| 3 | `43`<br>Cystic acne from PCOS ruining my confidence<br><small>PCOS</small> | `38` score=0.5181<br>Just got diagnosed with PCOS at 25, feeling lost<br><small>PCOS</small> | `63` hybrid=0.0315 source=both currentRank=2 qdrantRank=5<br>My gynaecologist put me on birth control pills for PCOS and I have mixed feelings<br><small>PCOS</small> |
| 4 | `39`<br>What actually works for PCOS weight management<br><small>PCOS</small> | `42` score=0.4761<br>PCOS and fertility - anyone here gotten pregnant naturally?<br><small>PCOS</small> | `38` hybrid=0.0313 source=both currentRank=5 qdrantRank=3<br>Just got diagnosed with PCOS at 25, feeling lost<br><small>PCOS</small> |
| 5 | `38`<br>Just got diagnosed with PCOS at 25, feeling lost<br><small>PCOS</small> | `63` score=0.4727<br>My gynaecologist put me on birth control pills for PCOS and I have mixed feelings<br><small>PCOS</small> | `39` hybrid=0.0306 source=both currentRank=4 qdrantRank=7<br>What actually works for PCOS weight management<br><small>PCOS</small> |

### unsupported_specific_no_result: Unsupported specific no-result case

- Query: `Find posts about a very specific unsupported topic with no matching discussions`
- Community: `all`
- Suggested annotation: `both_weak`
- Flags: `weak_semantic_score, hybrid_contains_consensus_results, weak_hybrid_consensus, current_false_positive_candidate, qdrant_false_positive_candidate, hybrid_false_positive_candidate`
- Overlap count: `3`

| Rank | Current search | Qdrant semantic | Hybrid merged |
|---:|---|---|---|
| 1 | `38`<br>Just got diagnosed with PCOS at 25, feeling lost<br><small>PCOS</small> | `39` score=0.2601<br>What actually works for PCOS weight management<br><small>PCOS</small> | `49` hybrid=0.0313 source=both currentRank=5 qdrantRank=3<br>Diabetes burnout is real and nobody talks about it<br><small>Diabetes</small> |
| 2 | `44`<br>Diagnosed Type 2 at 38, scared and confused<br><small>Diabetes</small> | `52` score=0.2600<br>Cannot sleep without my phone and I know its a problem<br><small>Mental Wellness</small> | `52` hybrid=0.0311 source=both currentRank=7 qdrantRank=2<br>Cannot sleep without my phone and I know its a problem<br><small>Mental Wellness</small> |
| 3 | `59`<br>Diagnosed with Hashimotos - is it different from regular hypothyroidism<br><small>Thyroid</small> | `49` score=0.2530<br>Diabetes burnout is real and nobody talks about it<br><small>Diabetes</small> | `62` hybrid=0.0301 source=both currentRank=9 qdrantRank=4<br>Inositol supplement - is it actually worth it for PCOS<br><small>PCOS</small> |
| 4 | `67`<br>Is it normal to feel worse after starting antidepressants<br><small>Mental Wellness</small> | `62` score=0.2248<br>Inositol supplement - is it actually worth it for PCOS<br><small>PCOS</small> | `38` hybrid=0.0164 source=current currentRank=1 qdrantRank=-<br>Just got diagnosed with PCOS at 25, feeling lost<br><small>PCOS</small> |
| 5 | `49`<br>Diabetes burnout is real and nobody talks about it<br><small>Diabetes</small> | `64` score=0.2208<br>Found out my HbA1c dropped from 8.1 to 6.4 in 4 months<br><small>Diabetes</small> | `39` hybrid=0.0164 source=qdrant currentRank=- qdrantRank=1<br>What actually works for PCOS weight management<br><small>PCOS</small> |

### cgm_alarms_night: CGM alarms at night

- Query: `CGM alarms at night`
- Community: `diabetes`
- Suggested annotation: `review_needed`
- Flags: `weak_semantic_score, hybrid_contains_consensus_results, weak_hybrid_consensus, overlap_found`
- Overlap count: `8`

| Rank | Current search | Qdrant semantic | Hybrid merged |
|---:|---|---|---|
| 1 | `65`<br>CGM sensor vs regular glucometer - is the continuous monitor worth the cost<br><small>Diabetes</small> | `65` score=0.4781<br>CGM sensor vs regular glucometer - is the continuous monitor worth the cost<br><small>Diabetes</small> | `65` hybrid=0.0328 source=both currentRank=1 qdrantRank=1<br>CGM sensor vs regular glucometer - is the continuous monitor worth the cost<br><small>Diabetes</small> |
| 2 | `44`<br>Diagnosed Type 2 at 38, scared and confused<br><small>Diabetes</small> | `45` score=0.2938<br>Why does my blood sugar spike even when I eat healthy<br><small>Diabetes</small> | `44` hybrid=0.0320 source=both currentRank=2 qdrantRank=3<br>Diagnosed Type 2 at 38, scared and confused<br><small>Diabetes</small> |
| 3 | `45`<br>Why does my blood sugar spike even when I eat healthy<br><small>Diabetes</small> | `44` score=0.2932<br>Diagnosed Type 2 at 38, scared and confused<br><small>Diabetes</small> | `45` hybrid=0.0320 source=both currentRank=3 qdrantRank=2<br>Why does my blood sugar spike even when I eat healthy<br><small>Diabetes</small> |
| 4 | `46`<br>Metformin stomach issues - does it ever get better<br><small>Diabetes</small> | `48` score=0.2908<br>Walking after meals changed my sugar numbers completely<br><small>Diabetes</small> | `48` hybrid=0.0306 source=both currentRank=7 qdrantRank=4<br>Walking after meals changed my sugar numbers completely<br><small>Diabetes</small> |
| 5 | `64`<br>Found out my HbA1c dropped from 8.1 to 6.4 in 4 months<br><small>Diabetes</small> | `49` score=0.2907<br>Diabetes burnout is real and nobody talks about it<br><small>Diabetes</small> | `64` hybrid=0.0305 source=both currentRank=5 qdrantRank=6<br>Found out my HbA1c dropped from 8.1 to 6.4 in 4 months<br><small>Diabetes</small> |
