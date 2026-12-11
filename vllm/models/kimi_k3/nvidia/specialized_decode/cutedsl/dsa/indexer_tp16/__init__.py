# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSA indexer chain at TP16 x DCP16 for 8 verify rows: IndexFront (front.py),
IndexerScore and the local
selects (indexer.py, select2.py, select7.py) and ExchangeMerge (topk_exchange.py);
index.py holds the MXFP4
key/query helpers and glue.py the hooks into QueryStage / IndexerStage."""
