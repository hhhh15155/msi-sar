"""Independent M2Heat redesigns and their matched controls."""

GROUPS = {
    'anchor': ('anchor_center', 'anchor_duplicate', 'anchor_fixed', 'anchor_mean',
               'anchor_max', 'anchor_graph'),
    'graph': ('graph_sar_uniform', 'graph_sar_self', 'graph_sar_msi',
              'graph_msi_uniform', 'graph_msi_sar'),
    'wavelet': ('haar_low_private', 'haar_private', 'haar_low_full', 'haar_full'),
    'mafi': ('mafi_msi_to_sar', 'mafi_sar_to_msi', 'mafi_both'),
    'prototype': ('prototype_joint', 'prototype_modal'),
    'interaction': ('interaction_add', 'interaction_same', 'interaction_shifted'),
    'fdconv': ('fdconv_msi_static', 'fdconv_msi', 'fdconv_sar_static', 'fdconv_sar'),
    'rotation': ('rotation_msi',),
    'spectral': ('spectral_global', 'spectral_shuffled', 'spectral_group'),
    'direction': ('gradient_sar', 'direction_sar'),
    'sensor': ('sensor_band_index', 'sensor_metadata'),
    'shared': ('shared_fcm', 'shared_fcm_ffm'),
    'frequency': ('frequency_spatial', 'frequency_fixed', 'frequency_soft'),
    'pad': ('pad_amp', 'pad_phase', 'pad_both'),
    'masked': ('masked_none', 'masked_dropout', 'masked_views'),
    'cafm': ('fusion_concat', 'fusion_cafm'),
    'alignment': ('alignment_ncc',),
    'intervention': ('intervention_same', 'intervention_complementary',
                     'intervention_missing', 'intervention_confidence'),
}

COUPLED_SETTINGS = {
    'coupled_full': ('residual', 'local', 'connected'),
    'coupled_local': ('residual', 'local', 'gap'),
    'coupled_global': ('residual', 'global', 'gap'),
    'coupled_feature_gate': ('feature', 'local', 'gap'),
    'coupled_add': ('residual', 'add', 'gap'),
    'coupled_geometric_readout': ('residual', 'local', 'geometric'),
    'coupled_mean_readout': ('residual', 'local', 'mean_exchange'),
}
VARIANT_GROUP = {variant: group for group, variants in GROUPS.items() for variant in variants}
VARIANT_GROUP.update(dict.fromkeys(COUPLED_SETTINGS, 'coupled'))
FULL_VARIANTS = ('haar_low_full', 'haar_full', *GROUPS['shared'], *GROUPS['pad'])
FROZEN_VARIANTS = (*GROUPS['prototype'], *GROUPS['alignment'])
PAIRED_VARIANTS = tuple(variant for variant in GROUPS['anchor'] if variant != 'anchor_center')
GRAPH_SETTINGS = {
    'graph_sar_uniform': ('sar', 'uniform'),
    'graph_sar_self': ('sar', 'sar'),
    'graph_sar_msi': ('sar', 'msi'),
    'graph_msi_uniform': ('msi', 'uniform'),
    'graph_msi_sar': ('msi', 'sar'),
    'anchor_graph': ('sar', 'msi'),
}
