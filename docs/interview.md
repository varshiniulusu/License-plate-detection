# Technical interview questions

1. **What does ANPR return?** A plate region and a candidate registration string, with scores for localization and OCR.

2. **Why use two detectors?** COCO vehicle classes identify cars, buses, motorcycles and trucks. A separately trained plate class localizes text.

3. **Why run the plate detector on the full frame?** It can recover a plate even when the vehicle detector misses its parent.

4. **How is a plate assigned to a vehicle?** The smallest detected vehicle containing the plate center wins. Unmatched plates retain an unknown type.

5. **What is a YOLO annotation?** A class index and normalized center coordinates, width and height for one object.

6. **Why use transfer learning?** Pretrained features give a small labeled dataset a better starting point for optimization.

7. **Why split by vehicle or clip?** Adjacent frames and repeated vehicles can inflate test scores if related examples cross splits.

8. **Which augmentation needs particular care?** Horizontal flips mirror the characters. This training configuration disables them.

9. **What does IoU measure?** Intersection area divided by union area for two bounding boxes.

10. **What is nonmaximum suppression?** It removes overlapping lower-scoring detections according to an IoU threshold.

11. **How does precision differ from recall?** Precision divides true positives by all predicted positives. Recall divides them by all labeled positives.

12. **How is F1 calculated?** It is the harmonic mean of precision and recall.

13. **What is mAP50–95?** It averages class average precision across IoU thresholds from 0.50 to 0.95 in 0.05 steps.

14. **Why crop before OCR?** The crop limits surrounding text and lets the recognizer spend resolution on the plate.

15. **What does CLAHE do?** It equalizes local histograms while clipping contrast amplification.

16. **When does rectification help?** A reliable plate quadrilateral can be mapped to a frontal rectangle before recognition.

17. **Why keep the original crop?** Sharpening and thresholding can erase faint strokes. The original provides an independent read.

18. **How do you handle two-line plates?** Group recognized fragments by vertical position, then sort fragments left to right within each row.

19. **How are ambiguous characters corrected?** A candidate positional format determines where a letter or digit is expected.

20. **How are uncommon formats handled?** The normalized text is retained and labeled for review.

21. **Why retain raw OCR?** Reviewers can identify when preprocessing or normalization changed a result.

22. **How is token confidence aggregated?** Each token contributes its score in proportion to its character count.

23. **How does tracking work?** Each frame greedily matches boxes to recent tracks by IoU, with one match per track and observation.

24. **How do you suppress duplicate reads?** The video session remembers accepted track IDs and registration numbers.

25. **When might two vehicles share one track?** At a crossing or occlusion their projected boxes can overlap enough for the matcher to switch identities.

26. **What is character error rate?** Total edit distance divided by the total number of reference characters.

27. **Why also use exact-match accuracy?** A single wrong character makes a registration incorrect even if character accuracy looks high.

28. **Which operations affect FPS?** Both detectors, crop preprocessing and repeated OCR calls contribute to frame inference time.

29. **Why use SQLite here?** A local transactional database provides durable optional history without running a database server.

30. **How would you evaluate deployment readiness?** Use held-out footage resembling the target camera, measure end-to-end exact reads and latency, inspect errors by condition, and define a review threshold.
