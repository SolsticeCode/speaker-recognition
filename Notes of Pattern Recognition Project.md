# Closet-set Speaker Recognition dengan penerapan fine-tuning ECAPA-TDNN
## Concepts to learn
ECAPA-TDNN, a neural network model
Voiceprint, output of the speaker identification model

## Variables
Random seed: `42`
Default analysis window: `1.5 s`
Default hop/step interval: `0.5 s`

## Workflow
### Get Audio Library
- Record using RecForge II or similar app on phone (the app deactivates Automatic Gain Control, records in ~~FLAC~~ WAV (SpeechBrain works natively with WAV) and in 16 kHz)
- Record 1 person at a time only in a quiet and consistent environment
	We could try to use 
	- the conference room in the library
	- a random empty classroom
- Record 3 recordings, each of:
	- the person reading random sentences
	- the person describing something
	- the person answering a question
- aim to have 60 second recording of every person 
### Program
1. Audio Preprocessing
	Trim silence, normalize volume, and convert audio to a consistent sample rate (commonly 16 kHz) and mono channel
2. Voice Embedding Extraction
3. Enrollment
4. Comparison & Matching
## Metrics
- Top-1 Classification Accuracy
	Percentage of new test voice files assigned to the right speaker.
- Confusion Matrix & Macro-F1
	Reveals if specific pairs of speakers with similar pitch/timbre are being confused, or if one speaker with fewer recordings is under-predicted.
- _(Optional)_ Thresholded rejection 
	If a new voice file might occasionally contain silence, noise, or an unknown outsider, set a minimum confidence/logit threshold so the model outputs `"Unknown"` rather than forcing a wrong guess.
## Scope
- Closed-set
	every test clip belongs to someone in our library
- Real-time Recognition (to be discussed)
## Decision to make
### What approach should we take
- [ ] Pre-trained Embeddings
	Use an open source pretrained apeaker embedding model (eg. SpeechBrain). 
- [ ] ~~Classic / Lightweight Approach~~
	~~Extract Mel-Frequency Cepstral Coefficients (WHAT IS IT?) and train a lightweight classifier~~