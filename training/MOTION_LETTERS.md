# J and Z motion recognition

The combined `src/predict.py` loads both trained models in one camera window.
Static letters are predicted continuously. Press S for a three-second countdown,
then sign J/Z during the two-second capture. Its result appears for two seconds
before static predictions resume. Motion capture does not continuously transcribe
an alphabet stream. Without motion weights, the camera runs static predictions
and displays that J/Z is unavailable.

Run commands from the project root using the project's virtual environment.

1. Record at least 10 clips per class (30 or more recommended):

   ```bash
   .venv/bin/python src/motion_camera.py collect --label J
   .venv/bin/python src/motion_camera.py collect --label Z
   .venv/bin/python src/motion_camera.py collect --label OTHER
   ```

   Press S, wait for the three-second countdown, and perform one complete gesture
   during the two-second recording. Press S again for another clip; Q exits.
   Keep the same hand visible throughout. Use the same hand for training and live
   use initially. Include varied positions, distances, speeds, and recording
   sessions. OTHER should contain static letters, idle hands, transitions, and
   ordinary movements that are neither J nor Z. Keep class counts similar.
   Clips append to `data/motion/<label>/` without replacing existing recordings.

2. Train:

   ```bash
   .venv/bin/python training/train_motion_model.py
   ```

   This saves `models/asl_motion.pt` and reports results on held-out clips.
   Recordings from the same session may be very similar. Separately recorded
   sessions are needed to assess real-world accuracy.

3. Run the combined alphabet predictor:

   ```bash
   .venv/bin/python src/predict.py
   ```

   Or run the standalone motion predictor:

   ```bash
   .venv/bin/python src/motion_camera.py predict
   ```

   Press S, wait for the countdown, and sign once. Results are J, Z, or
   "No confident J/Z". A softmax score is a model score, not a guarantee that a
   sign is correct. Clips with inadequate tracking are rejected for retry.

The supplied `models/asl_motion.pt` was trained on a small set of recordings;
retrain with your own clips for better results.
The static CSV cannot train a motion model because it has no gesture sequences.
