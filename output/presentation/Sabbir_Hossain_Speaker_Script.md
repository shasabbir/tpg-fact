# Speaker Script

**Adaptive Evidence Selection in Multimodal Fact-Checking Under Retrieval and Calibration Constraints**

Sabbir Hossain  
ID 26-94030-1

**Target time: 7 minutes 30 seconds**

## Slide 1 — Title and opening (0:00–0:32)

Good morning. I’m Sabbir Hossain, and my ID is 26-94030-1. This study asks how a fact-checking system can give people a short list of evidence they can actually review. We tested different ways of choosing that list. I’ll show where the evidence gets lost, when a shorter list works well, and what happens when we check the verdict separately.

## Slide 2 — Why fact-checkers need a short evidence list (0:32–1:26)

Imagine a post that says a flood photo was taken today. To check it, I might need the original photo and a page that tells me when and where it appeared. If the system never pulls up that page, changing the selection rule can’t bring it back. And even when the right page appears, the short excerpt might leave out the date that settles the claim.

That is why we studied the evidence list itself. A reviewer needs enough useful material to check a verdict, and every extra item takes time to review. We wanted to see where a more flexible selection rule could help.

## Slide 3 — Same candidates, different selection rules (1:26–2:28)

Here’s how we made the comparison fair. We first retrieved a list of candidate text and images for each claim. Within each comparison, every rule started with that same list. Next, we scored the candidates. Calibration adjusts those scores so they can better reflect how likely each item is to match the annotated evidence.

We compared a fixed number of items with a score cutoff and a method called expected F1. Expected F1 looks at different lengths of the ranked list and picks the length with the best estimated balance of precision and recall. We also tested a switch between it and thresholding. Finally, we used the same verifier for the verdict comparison. We evaluated both benchmarks on development data, with the formal test sets kept sealed.

## Slide 4 — Retrieval set the ceiling (2:28–3:20)

Before looking at the selection rules, we checked which evidence was available in the first place. On AVerImaTeC, ninety-one of the one hundred and fifty-two claims had none of their annotated sources in the ranked pool. Forty-two had some, and only nineteen had all of them. So for around six in ten claims, every selector started with zero exact-source recall available.

We also found that a modest reranking change on MOCHEG raised the best exact evidence F1 possible from those packets, from about point four two nine to point four three five. Measuring that ceiling tells us where retrieval improvement is needed before we change the selector.

## Slide 5 — Nearly the same F1 with 31% fewer items (3:20–4:11)

On MOCHEG, calibrated expected F1 returned about three point six items per claim. Thresholding returned about five point three. That’s roughly thirty-one percent fewer items for someone to review.

The evidence F1 scores were close. Thresholding reached eighteen point six four on a hundred-point scale, and expected F1 reached eighteen point one five. Thresholding had a small lead on that measure. Expected F1 also improved on the fixed top-five rule by about one F1 point. So this gives us a practical choice. If a reviewer has a tight budget, expected F1 can shorten the list while keeping most of the evidence score.

## Slide 6 — Calibration improved the shorter list (4:11–5:06)

On the second benchmark, we compared expected F1 using raw scores with the same rule using calibrated scores. The raw version returned almost ten items per claim. After calibration, that fell to just over three. At the same time, its exact-source F1 rose from just under five to a little over ten on the hundred-point scale.

That is an improvement of five point three two percentage points. The adjusted interval stays above zero, from two point two one to eight point eight five points. This was the clearest result in the AVerImaTeC comparison. It shows that how we score the candidates changes both the size of the returned list and how closely it matches the annotated sources.

## Slide 7 — Smaller sets missed more reference evidence (5:06–6:02)

Exact-source matching gives credit for returning the annotated source. In practice, a different article can report the same fact. So we also used Gemma to compare what the selected excerpts actually said with the annotated reference evidence.

After calibration, a larger share of the returned evidence matched the references, so precision went up. But we recovered a smaller share of all the reference evidence, so recall fell from about seventeen percent to nine percent. We also found semantic matches in five hundred and twenty-five outputs that shared no exact sources with the annotations. That is a reason to report both views. The semantic check used a single automated judge, and the selected evidence in that evaluation was all text.

## Slide 8 — The switch led on MOCHEG evidence F1 (6:02–6:50)

The switch tries to choose between thresholding and expected F1 by estimating whether the candidate list covers the evidence. On MOCHEG it had the highest average evidence score. The lead was small, and our comparison did not establish that it was better than thresholding.

We also checked the verdict separately. On AVerImaTeC, the difference was too uncertain to establish that the switch preserved verdict performance within our chosen margin. This matters because evidence selection and verdict quality answer different questions. We can show where the selection rule looks promising and still check whether that improvement carries through to the final decision.

## Slide 9 — Report the evidence behind the verdict (6:50–7:30)

The main contribution is a clearer way to evaluate evidence selection. We can ask which evidence the system could reach, how many items it asked someone to review, and how well those items supported the final verdict.

The strongest practical result is that calibration can make expected F1 more selective. On MOCHEG it offered a shorter list with a small F1 cost relative to thresholding. On AVerImaTeC it improved exact-source F1 relative to raw scores, while semantic recall fell. Reporting all of that together gives a reviewer a much clearer picture. Thank you.
