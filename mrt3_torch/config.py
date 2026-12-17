"""MRT3 constants (magenta_rt/config.py and mlx/model.py, release mrt3-3.0.0)."""
NUM_RESERVED_TOKENS = 6
TOKEN_OFFSET = NUM_RESERVED_TOKENS + 1   # input tokens with a dropout row; -1 (masked) -> row 6
CFG_TOKEN_OFFSET = NUM_RESERVED_TOKENS
CODEBOOK_SIZE = 1024
NUM_CODEBOOKS = 12        # output SpectroStream RVQ levels
INPUT_RVQ = 8             # input SpectroStream RVQ levels
MUSICCOCA_RVQ = 12
MULAN_VOCAB = 1031        # 1024 + 7 per MusicCoCa level
REGULAR_CHANNEL_SIZES = [1031] * 8 + [14, 32, 27, 32]  # audio x8, role, cfg musiccoca/audio/role
WINDOW = 50               # past keys kept by every windowed attention (plus the current one)
DAD_RATE, DAD_ALPHA = 0.999, 0.9
SAMPLE_RATE = 48000
FRAME_SAMPLES = 1920      # 25 frames per second

ROLE_NAMES = ('bass', 'drums', 'other', 'bass+drums', 'bass+other', 'drums+other', 'bass+drums+other')

# (step, max_bin, min_value) of the guidance tokens; README recommends musiccoca 1.4, audio 0.6, role 3.6.
CFG_TOKENS = {'musiccoca': (0.2, 25, -1.0), 'audio': (0.1, 20, 0.0), 'role': (0.2, 25, -1.0)}
DEFAULT_CFG = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}


def cfg_token(name, value):
  step, max_bin, lo = CFG_TOKENS[name]
  b = round((value - lo) / step)
  return min(max(b, 0), max_bin) + CFG_TOKEN_OFFSET


def input_tokens(style, audio, role, cfg):
  """style: 12 MusicCoCa tokens (-1 masked), audio: 8 codes (-1 masked), role: index or -1."""
  ids = [t + TOKEN_OFFSET for t in list(style) + list(audio) + [role]]
  return ids + [cfg_token(k, cfg[k]) for k in ('musiccoca', 'audio', 'role')]
