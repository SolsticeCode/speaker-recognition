# Real Time Closed Set Speaker Verification dengan ECAPA-TDNN

## Variables
Random seed: `42`
Default analysis window: `1.5 s`
Default hop/step interval: `0.5 s`

## Workflow
### Get Audio Library
- Record using RecForge II or similar app on phone (the app deactivates Automatic Gain Control, records in WAV (SpeechBrain works natively with WAV) and in 16 kHz)
- Record 1 person at a time only in a quiet and consistent environment
	We could try to use 
	- the conference room in the library
	- a random empty classroom
- Record 3 recordings, each of:
	- the person reading random sentences
	- the person describing something
	- the person answering a question
- aim to have 60 second recording of every person 

### Audio Preprocessing
Trim silence, normalize volume, and convert audio to a consistent sample rate (commonly 16 kHz) and mono channel

## Validation Metrics
- Top-1 Classification Accuracy
	Percentage of new test voice files assigned to the right speaker.
- Confusion Matrix & Macro-F1
	Reveals if specific pairs of speakers with similar pitch/timbre are being confused, or if one speaker with fewer recordings is under-predicted.
- Thresholded rejection 
	If a new voice file might occasionally contain silence, noise, or an unknown outsider, set a minimum confidence/logit threshold so the model outputs `"Unknown"` rather than forcing a wrong guess.

## Scope
- Closed-set
	every test clip belongs to someone in our library
- Real-time Recognition
	
## Decision to make
-

## References

### Bibtex (Copy this and import it to Zotero/Mendeley)

@article{wang_additive_2018,
	title = {Additive {Margin} {Softmax} for {Face} {Verification}},
	copyright = {Creative Commons Attribution Share Alike 4.0 International},
	url = {https://arxiv.org/abs/1801.05599},
	doi = {10.48550/ARXIV.1801.05599},
	abstract = {In this paper, we propose a conceptually simple and geometrically interpretable objective function, i.e. additive margin Softmax (AM-Softmax), for deep face verification. In general, the face verification task can be viewed as a metric learning problem, so learning large-margin face features whose intra-class variation is small and inter-class difference is large is of great importance in order to achieve good performance. Recently, Large-margin Softmax and Angular Softmax have been proposed to incorporate the angular margin in a multiplicative manner. In this work, we introduce a novel additive angular margin for the Softmax loss, which is intuitively appealing and more interpretable than the existing works. We also emphasize and discuss the importance of feature normalization in the paper. Most importantly, our experiments on LFW BLUFR and MegaFace show that our additive margin softmax loss consistently performs better than the current state-of-the-art methods using the same network architecture and training dataset. Our code has also been made available at https://github.com/happynear/AMSoftmax},
	urldate = {2026-11-29},
	publisher = {arXiv},
	author = {Wang, Feng and Liu, Weiyang and Liu, Haijun and Cheng, Jian},
	year = {2018},
	note = {Version Number: 4},
	keywords = {FOS: Computer and information sciences, Computer Vision and Pattern Recognition (cs.CV)},
	annote = {Other
Published in Signal Processing Letters, Volume: 25 Issue: 7 Pages: 926-930},
}

@article{desplanques_ecapa-tdnn_2020,
	title = {{ECAPA}-{TDNN}: {Emphasized} {Channel} {Attention}, {Propagation} and {Aggregation} in {TDNN} {Based} {Speaker} {Verification}},
	copyright = {arXiv.org perpetual, non-exclusive license},
	shorttitle = {{ECAPA}-{TDNN}},
	url = {https://arxiv.org/abs/2005.07143},
	doi = {10.48550/ARXIV.2005.07143},
	abstract = {Current speaker verification techniques rely on a neural network to extract speaker representations. The successful x-vector architecture is a Time Delay Neural Network (TDNN) that applies statistics pooling to project variable-length utterances into fixed-length speaker characterizing embeddings. In this paper, we propose multiple enhancements to this architecture based on recent trends in the related fields of face verification and computer vision. Firstly, the initial frame layers can be restructured into 1-dimensional Res2Net modules with impactful skip connections. Similarly to SE-ResNet, we introduce Squeeze-and-Excitation blocks in these modules to explicitly model channel interdependencies. The SE block expands the temporal context of the frame layer by rescaling the channels according to global properties of the recording. Secondly, neural networks are known to learn hierarchical features, with each layer operating on a different level of complexity. To leverage this complementary information, we aggregate and propagate features of different hierarchical levels. Finally, we improve the statistics pooling module with channel-dependent frame attention. This enables the network to focus on different subsets of frames during each of the channel's statistics estimation. The proposed ECAPA-TDNN architecture significantly outperforms state-of-the-art TDNN based systems on the VoxCeleb test sets and the 2019 VoxCeleb Speaker Recognition Challenge.},
	urldate = {2026-11-29},
	publisher = {arXiv},
	author = {Desplanques, Brecht and Thienpondt, Jenthe and Demuynck, Kris},
	year = {2020},
	note = {Version Number: 3},
	keywords = {FOS: Computer and information sciences, Audio and Speech Processing (eess.AS), FOS: Electrical engineering, electronic engineering, information engineering, Sound (cs.SD)},
	annote = {Other
proceedings of INTERSPEECH 2020},
}

@article{ravanelli_open-source_2024,
	title = {Open-{Source} {Conversational} {AI} with {SpeechBrain} 1.0},
	volume = {25},
	url = {http://jmlr.org/papers/v25/24-0991.html},
	number = {333},
	journal = {Journal of Machine Learning Research},
	author = {Ravanelli, Mirco and Parcollet, Titouan and Moumen, Adel and Langen, Sylvain de and Subakan, Cem and Plantinga, Peter and Wang, Yingzhi and Mousavi, Pooneh and Libera, Luca Della and Ploujnikov, Artem and Paissan, Francesco and Borra, Davide and Zaiem, Salah and Zhao, Zeyu and Zhang, Shucong and Karakasidis, Georgios and Yeh, Sung-Lin and Champion, Pierre and Rouhe, Aku and Braun, Rudolf and Mai, Florian and Zuluaga-Gomez, Juan and Mousavi, Seyed Mahed and Nautsch, Andreas and Nguyen, Ha and Liu, Xuechen and Sagar, Sangeet and Duret, Jarod and Mdhaffar, Salima and Laperrière, Gaëlle and Rouvier, Mickael and Mori, Renato De and Estève, Yannick},
	year = {2024},
}

@misc{ravanelli_speechbrain_2021,
	title = {{SpeechBrain}: {A} {General}-{Purpose} {Speech} {Toolkit}},
	author = {Ravanelli, Mirco and Parcollet, Titouan and Plantinga, Peter and Rouhe, Aku and Cornell, Samuele and Lugosch, Loren and Subakan, Cem and Dawalatabad, Nauman and Heba, Abdelwahab and Zhong, Jianyuan and Chou, Ju-Chieh and Yeh, Sung-Lin and Fu, Szu-Wei and Liao, Chien-Feng and Rastorgueva, Elena and Grondin, François and Aris, William and Na, Hwidong and Gao, Yan and Mori, Renato De and Bengio, Yoshua},
	year = {2021},
	annote = {arXiv:2106.04624},
}

@article{nagrani_voxceleb_2019,
	title = {Voxceleb: {Large}-scale speaker verification in the wild},
	journal = {Computer Science and Language},
	publisher = {Elsevier},
	author = {Nagrani, Arsha and Chung, Joon Son and Xie, Weidi and Zisserman, Andrew},
	year = {2019},
}

@inproceedings{chung_voxceleb2_2018,
	title = {{VoxCeleb2}: {Deep} {Speaker} {Recognition}},
	booktitle = {{INTERSPEECH}},
	author = {Chung, J. S. and Nagrani, A. and Zisserman, A.},
	year = {2018},
}

@inproceedings{nagrani_voxceleb_2017,
	title = {{VoxCeleb}: a large-scale speaker identification dataset},
	booktitle = {{INTERSPEECH}},
	author = {Nagrani, A. and Chung, J. S. and Zisserman, A.},
	year = {2017},
}

@misc{soen_rejection_2025,
	title = {Rejection via {Learning} {Density} {Ratios}},
	url = {http://arxiv.org/abs/2405.18686},
	doi = {10.48550/arXiv.2405.18686},
	abstract = {Classification with rejection emerges as a learning paradigm which allows models to abstain from making predictions. The predominant approach is to alter the supervised learning pipeline by augmenting typical loss functions, letting model rejection incur a lower loss than an incorrect prediction. Instead, we propose a different distributional perspective, where we seek to find an idealized data distribution which maximizes a pretrained model's performance. This can be formalized via the optimization of a loss's risk with a \${\textbackslash}varphi\$-divergence regularization term. Through this idealized distribution, a rejection decision can be made by utilizing the density ratio between this distribution and the data distribution. We focus on the setting where our \${\textbackslash}varphi\$-divergences are specified by the family of \$α\$-divergence. Our framework is tested empirically over clean and noisy datasets.},
	urldate = {2026-12-03},
	publisher = {arXiv},
	author = {Soen, Alexander and Husain, Hisham and Schulz, Philip and Nguyen, Vu},
	month = may,
	year = {2025},
	note = {arXiv:2405.18686 [stat.ML]},
	keywords = {Computer Science - Machine Learning, Statistics - Machine Learning},
	annote = {Comment: Compared to published version, a typo in Appendix Section E has been fixed},
	file = {Preprint PDF:/home/solstice/Zotero/storage/E2A9L5BV/Soen et al. - 2025 - Rejection via Learning Density Ratios.pdf:application/pdf;Snapshot:/home/solstice/Zotero/storage/TQTGGGPS/2405.html:text/html},
}