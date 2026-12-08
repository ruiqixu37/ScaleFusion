"""ScaleFusion replication: overlap all-to-all with ST-DiT layer compute (Yang et al., MLSys 2025).

Modules:
  partition  PartitionTable(T, S, P, NT, NS): jagged slice-then-shard table
  comm       block-level all-to-all T->S / S->T, async handles
  schedule   run_blocks(): the corrected Algorithm 1 (intra + inter-layer)
  adapter    sharded prologue / block calls / epilogue around Open-Sora's STDiT3
"""
