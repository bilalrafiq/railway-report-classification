# Software and data attribution

The original model and feature-tokenizer code in dependencies/model.py and dependencies/model_zoo.py is preserved byte-for-byte from the reviewed railway repository, scientific commit2eb0c9a7363c7889ef74ad90409f761f6ca79321. Preserve all existing source notices and software attribution from that repository: https://github.com/bilalrafiq/railway-report-classification. The project approved the MIT License for project code in that commit. This experimental package is a separate binary-task adaptation; it does not change the scientific checkout.

The modality-attention comparator is a controlled two-stream adaptation of Gu and Budhkar2021, DOI10.18653/v1/2021.maiworkshop-1.10. The pinned upstream source and Apache-2.0 license are retained under research_gu_budhkar/. That upstream license applies to upstream material. The adaptation uses shared learned text/structured encoders and common LayerNorm/classifier, rather than claiming reproduction of the full toolkit or published scores.

The clothing CSV is not redistributed here. Its source identities and uploader-advertised CC0 terms are in split_preparation/ACCEPTED_DATA_AUDIT.json. The commercial origin is anonymous, and the pinned mirror has not been byte-compared with a separate Kaggle archive. Software licenses do not establish data rights.
