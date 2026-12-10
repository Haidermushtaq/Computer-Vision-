# Lab 14: Answers

Haider Mushtaq (FA23-BAI-044)

Answers to the three analytical assessment questions, plus the Stage 4 hand
calculation. Box coordinates are $(x_1, y_1, x_2, y_2)$ in pixels, with
continuous coordinates, so width $= x_2 - x_1$ and there is no $+1$.

---

### Q1. The NMS dilemma in clustered ulcers

**Question.** Greedy non-maximum suppression removes duplicate boxes using a fixed IoU
threshold. Explain why this fails when several ulcers sit close together, and how the
query-based matching in DETR and RT-DETR removes the problem.

A CNN detector predicts densely. Every grid cell or anchor near a lesion fires, so each
real ulcer gets several overlapping boxes. Greedy NMS sorts these by score, keeps the top
box and deletes every other box whose IoU with it is above a fixed threshold $\tau$, for
example 0.50. NMS has no idea whether two boxes describe the same lesion or two different
lesions. It only looks at overlap.

For two small neighbouring ulcers this breaks easily:

* Take two 24x24 ulcers whose centres are 6 px apart. The overlap is $18 \times 24 = 432$
  and the union is $2(576) - 432 = 720$, so IoU $= 0.60 > 0.50$. The weaker of the two
  true lesions is deleted.
* Small boxes are also the least precisely regressed. A 3 to 4 px drift is a big fraction
  of a 20 px box, so the predicted box for ulcer B often slides toward ulcer A and pushes
  their IoU even higher.
* Sometimes one box that covers both lesions scores highest, and it then suppresses both
  individual boxes.

Changing $\tau$ does not fix it. A high $\tau$ keeps neighbours but also leaves duplicate
boxes on isolated ulcers, which means more false positives. A low $\tau$ removes
duplicates but deletes neighbours, which means more false negatives. One fixed number
cannot be right for both isolated and clustered lesions. Soft-NMS or a higher $\tau$ only
soften the trade-off.

**How DETR and RT-DETR remove the problem.** DETR predicts a fixed set of $N$ outputs from
$N$ learned object queries. In training, the Hungarian algorithm finds the one-to-one
assignment $\hat\sigma$ between ground-truth objects and queries that minimises the total
matching cost:

$$\hat\sigma = \arg\min_\sigma \sum_i \Big[-\hat p_{\sigma(i)}(c_i) + \lambda_{L1}\lVert b_i - \hat b_{\sigma(i)}\rVert_1 + \lambda_{giou}\big(1-\text{GIoU}(b_i,\hat b_{\sigma(i)})\big)\Big]$$

Each ulcer is matched to exactly one query, and every unmatched query is trained to predict
"no object". A second query that also predicts ulcer A is therefore penalised by the loss
itself, so the model learns to avoid duplicates. The decoder self-attention lets queries
see each other, so two queries learn to split two adjacent ulcers between them even when
their boxes overlap with IoU 0.6 or more.

At inference no NMS is applied. We simply keep the queries whose score passes the
threshold. Overlap between two boxes is no longer a reason to delete one, so clustered
lesions survive. RT-DETR keeps this NMS-free design and adds a multi-scale hybrid encoder
and IoU-aware query selection, which also makes it fast enough for real-time use. The
duplicate removal is learned, so with small datasets a few duplicates can still appear,
but they are not caused by a geometric threshold.

---

### Q2. Image pyramids vs Feature Pyramid Networks

**Question.** Compare the classical image pyramid with a Feature Pyramid Network for
detecting multi-scale objects. Discuss the computational cost of each and what each one
means for very small lesions.

**Image pyramid (classical sliding window).** The image is resized to $L$ scales and the
full feature extraction plus classifier is run on every level. With scale ratio $r$ between
levels the pixels processed are $HW(1 + r^2 + r^4 + \dots) \approx HW/(1-r^2)$. To find
lesions smaller than the window the image must also be upsampled, and the 1.5x level alone
has 2.25x the pixels. Cost is roughly $O(HW \cdot s_{max}^2/(1-r^2) \cdot D)$ for feature
extraction plus one classifier call per window, and nothing is shared between levels. In
this notebook that is why the classical detector runs at only a few FPS on CPU.

For tiny ulcers, each level keeps full spatial resolution, so HOG still sees the fine edge
of a 20 px lesion. The problem is semantics. The features are low-level gradients and
texture with no context, so a bright glare edge and a pale ulcer border look alike.
Upsampling adds pixels but not information.

**FPN (YOLO PAN-FPN, Faster R-CNN FPN).** The image goes through the backbone once. The FPN
takes the backbone maps $C_3, C_4, C_5$, adds a top-down path
$P_l = \text{Conv}(C_l) + \text{Up}(P_{l+1})$ through lateral 1x1 convolutions, and detects
at several strides of 8, 16 and 32. The extra cost over the backbone is small, roughly 10
to 20%, so multi-scale detection is almost free compared with an image pyramid. The
high-resolution $P_3$ map now carries both fine spatial detail from $C_3$ and strong
semantics from the upsampled deep maps, which is what helps tell an ulcer from glare.

The limit for tiny ulcers is stride. A 24 px lesion is 3x3 cells on $P_3$ at stride 8, but
less than one cell on $P_5$ at stride 32, so it is only detectable on $P_3$. A lesion under
about 16 px covers about 2x2 cells, and the backbone's early downsampling has already
blurred it. That is why we train at 640 px while the images are 416 px, use Copy-Paste of
small lesions, and why adding a P2 head at stride 4 or tiled inference with SAHI are the
next steps.

| | Image pyramid | FPN |
|---|---|---|
| Forward passes | one per scale, nothing shared | one, features shared |
| Cost | ~ $1/(1-r^2)$ times one scale, more if upsampled | ~ 1.1 to 1.2 times the backbone |
| Tiny lesion spatial detail | kept at every level (raw pixels) | kept mainly on P3 (stride 8), lost on deeper levels |
| Tiny lesion semantics | weak handcrafted features | strong, injected top-down |

---

### Q3. Clinical risk trade-offs

**Question.** In a clinical setting, a missed ulcer and a false alarm do not cost the same.
Explain how you would choose the confidence threshold and formulate the loss to reflect
that difference.

A false negative, meaning a missed early or malignant ulcer, can delay treatment. A false
positive, meaning glare called an ulcer, costs a clinician a few seconds. So the detector
should be run at high sensitivity while keeping false alarms per image low enough that
clinicians keep trusting it.

**Choosing the confidence threshold**

1. Calibrate scores on the validation set first with temperature scaling, so that 0.3 means
   roughly the same thing for every image.
2. Plot a FROC curve, sensitivity against false positives per image, on the validation set.
   Pick the highest threshold that still reaches the target sensitivity, for example 95% of
   ulcers, and confirm the false positives per image there is acceptable, for example below 1.
3. Use a lower threshold for small boxes than for large ones, because tiny lesions get lower
   scores and are the ones most often missed.
4. Use two tiers in the interface. High-confidence detections are flagged, and a "please
   review" tier between the low and high thresholds is shown more quietly. This keeps recall
   high without flooding the screen.
5. Handle glare specifically with hard negative mining on glare, which Stage 1 demonstrates,
   glare-heavy negatives in training, and a rule that drops a low-score box only when most of
   its area is specular glare. High-score boxes are never auto-removed.
6. Use a higher NMS IoU, or Soft-NMS, or an NMS-free model like RT-DETR, so neighbouring
   lesions are not deleted.

**Loss formulation**

* **Focal Loss**, $FL(p_t) = -\alpha_t (1-p_t)^\gamma \log p_t$. Most windows are easy healthy
  background. The $(1-p_t)^\gamma$ factor with $\gamma \approx 2$ shrinks their loss so
  training focuses on the hard cases: glare spots that look like ulcers, which are hard
  negatives, and faint tiny ulcers, which are hard positives. Setting $\alpha$ for the ulcer
  class above 0.5 tilts the model toward recall, which matches the clinical cost.
* **CIoU Loss**, $\mathcal{L}_{CIoU} = 1 - \text{IoU} + \rho^2(b, b^{gt})/c^2 + \alpha v$. The
  centre distance term gives a useful gradient even when a predicted box does not overlap a
  small ulcer at all, because plain IoU loss is flat there. The aspect ratio term $v$ fixes
  elongated lesions. Better localisation means fewer predictions just under IoU 0.5, so fewer
  pairs of one false positive plus one false negative for the same lesion. For very small
  lesions a Wasserstein-distance box loss (NWD) is a known improvement, because IoU is so
  sensitive to pixel shifts at that size.
* Asymmetric costs can also be put directly into the loss, for example a larger weight on
  positive ulcer classification terms, so that missing a lesion costs more than raising a
  false alarm.

Together: train with focal plus CIoU so the model ranks ulcers above glare as well as
possible, then pick the threshold from the validation FROC at the target sensitivity, and
use review tiers so the remaining false positives cost little clinician time.

---

### Stage 4. Hand calculation of IoU, GIoU and NMS

**Formulas**

$$\text{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|},\qquad |A\cup B| = |A| + |B| - |A\cap B|$$

$$\text{GIoU}(A,B)=\text{IoU}(A,B)-\frac{|C|-|A\cup B|}{|C|}$$

where $C$ is the smallest box enclosing both $A$ and $B$.

**The boxes**

| Box | $x_1$ | $y_1$ | $x_2$ | $y_2$ | score |
|---|---|---|---|---|---|
| $B_1$ (prediction) | 120 | 80 | 220 | 170 | 0.91 |
| $B_2$ (prediction) | 135 | 95 | 240 | 185 | 0.78 |
| $B_{gt}$ (ground truth) | 125 | 85 | 230 | 175 | |

**Step 1. Areas**

* $|B_1| = (220-120)(170-80) = 100 \times 90 = 9000$
* $|B_{gt}| = (230-125)(175-85) = 105 \times 90 = 9450$

**Step 2. Intersection of $B_1$ and $B_{gt}$**

* $x_1 = \max(120,125)=125$, $y_1=\max(80,85)=85$, $x_2=\min(220,230)=220$, $y_2=\min(170,175)=170$
* $|B_1\cap B_{gt}| = (220-125)(170-85) = 95 \times 85 = 8075$

**Step 3. Union and IoU**

* $|B_1\cup B_{gt}| = 9000 + 9450 - 8075 = 10375$
* $\text{IoU} = 8075 / 10375 = \mathbf{0.7783}$

**Step 4. Enclosing box $C$ and GIoU**

* $C = (\min(120,125), \min(80,85), \max(220,230), \max(170,175)) = (120, 80, 230, 175)$
* $|C| = 110 \times 95 = 10450$
* $\text{GIoU} = 0.7783 - (10450 - 10375)/10450 = 0.7783 - 0.0072 = \mathbf{0.7711}$

**Step 5. NMS with IoU threshold 0.50**

1. Sort by score. $B_1$ at 0.91 comes first, then $B_2$ at 0.78. Keep $B_1$.
2. $|B_2| = 105 \times 90 = 9450$. For the intersection of $B_1$ and $B_2$:
   $x_1=135$, $y_1=95$, $x_2=220$, $y_2=170$, so the area is $85 \times 75 = 6375$.
3. Union $= 9000 + 9450 - 6375 = 12075$, so $\text{IoU}(B_1,B_2) = 6375/12075 = \mathbf{0.5280}$.
4. $0.5280 > 0.50$, so $B_2$ is suppressed and $B_1$ survives.

Note how close 0.528 is to 0.50. If $B_2$ had belonged to a second, neighbouring ulcer, it
would have been deleted too. That is the clustered-lesion NMS trap from Q1.
