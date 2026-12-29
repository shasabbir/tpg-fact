# Speaker Script

**Adaptive Evidence Selection in Multimodal Fact-Checking Under Retrieval and Calibration Constraints**

Sabbir Hossain  
ID 26-94030-1

**Target finish: 7:40. Hard stop: 8:00.**

Timing checkpoints include time to point to charts and change slides. Aim to start Slide 6 by 3:59 and the closing slide by 6:45.

## Slide 1 — Title and opening (0:00–0:29)

Good morning. I’m Sabbir Hossain, and my ID is 26-94030-1. My study asks how a fact-checking system can give a reviewer a short, useful evidence list. I’ll explain how we compared the selection rules, where evidence went missing, and what we learned about shorter lists.

## Slide 2 — Why fact-checkers need a short evidence list (0:29–1:19)

Imagine a post that says a flood photo was taken today. To check it, a reviewer might need the original photo and a page that establishes its date. If retrieval misses that page, the selection rule can’t recover it. Even when the right page appears, the selected excerpt might omit the date.

We studied this step because a verdict should come with evidence people can inspect. Each extra item takes time to review, so we wanted to see when a shorter list could still be useful.

## Slide 3 — Same candidates, different selection rules (1:19–2:19)

We first retrieved candidate text and images for each claim. Every selection rule started from the same candidates. Calibration adjusted their scores to better reflect how likely each item was to match the annotated evidence.

We compared a fixed number of items, a score cutoff, and expected F1. Expected F1 tries different lengths of the ranked list and chooses the length with the best estimated balance of precision and recall. We also tested a switch between expected F1 and thresholding. A shared verifier let us compare the verdicts separately. We used development data from MOCHEG and AVerImaTeC and kept both formal test sets sealed.

## Slide 4 — Retrieval set the ceiling (2:19–3:07)

Before comparing selectors, we checked which sources were available. On AVerImaTeC, ninety-one of the one hundred and fifty-two claims had none of their annotated sources in the ranked pool. That’s about six in ten claims. Only nineteen had all their annotated sources available.

On MOCHEG, a small change to retrieval ranking raised the best evidence F1 possible from the candidate lists, as shown on the right. Measuring this ceiling helps us see which losses happen before selection begins.

## Slide 5 — Nearly the same F1 with 31% fewer items (3:07–3:59)

On MOCHEG, calibrated expected F1 returned about three point six items per claim. Thresholding returned about five point three. That gives the reviewer thirty-one percent fewer items to inspect.

The evidence F1 scores were close. Thresholding reached about eighteen point six on a hundred-point scale, and expected F1 reached about eighteen point two. Expected F1 also beat the fixed top-five rule by about one F1 point. This is a practical option when a reviewer wants a shorter list and can accept a small evidence-score cost.

## Slide 6 — Calibration improved the shorter list (3:59–4:54)

On AVerImaTeC, we compared the same expected F1 rule before and after calibration. The returned list fell from nearly ten items per claim to just over three. At the same time, exact-source F1 rose from just under five to just over ten on a hundred-point scale.

That’s a gain of five point three two percentage points, and the adjusted interval stays above zero. This is the clearest result on the second benchmark. Adjusting the candidate scores changed both the size of the list and how well it matched the annotated sources.

## Slide 7 — Smaller sets missed more reference evidence (4:54–5:52)

A different article can report the same fact as an annotated source. So we also used Gemma to compare the selected excerpts with the reference evidence by meaning.

After calibration, a larger share of the returned evidence matched, so precision rose. But the shorter lists covered less of the reference evidence, and recall fell from about seventeen percent to nine percent. As the figure on the right shows, the judge sometimes found a match even when there was no exact source overlap. This check used one automated judge, and the selections it assessed were all text.

## Slide 8 — The switch led on MOCHEG evidence F1 (5:52–6:45)

The switch estimates whether the candidate list covers the evidence, then picks thresholding or expected F1. It had the highest average evidence F1 on MOCHEG. The lead was small, so the comparison did not establish superiority over thresholding.

On AVerImaTeC, we checked whether the switch preserved verdict performance within our chosen margin. The results were too uncertain to establish that. This is why we checked verdicts separately. A gain on evidence matching can matter, and we still need to see whether it helps the final decision.

## Slide 9 — Report the evidence behind the verdict (6:45–7:40)

The main contribution is a clearer way to evaluate evidence selection. First, check what retrieval made available. Then ask how many items the reviewer had to inspect and how well those items supported a verdict.

Our results give two useful examples. Expected F1 offered a shorter list on MOCHEG at a small evidence F1 cost. On AVerImaTeC, calibration made the list shorter and improved exact-source matching, while semantic recall fell. Reporting those measures together makes the trade-off clear. Thank you.
