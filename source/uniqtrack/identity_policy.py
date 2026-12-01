"""Dataset annotation identity validity, not classifier class-index validity."""


def valid_raw_identity(dataset, raw_identity):
    # DanceTrack starts at zero; MOT17/MOT20 and legacy unknown schemas retain
    # their existing strictly-positive convention. Negative IDs remain unknown.
    return raw_identity >= 0 if dataset == 'DanceTrack' else raw_identity > 0
