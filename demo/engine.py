"""PE detection engine for the TAKA10 attention demo.

One pinned checkpoint (SHA-256 checked before torch.load): Signature-Static Attention
trained on EMBER2024 features, with a malware head (malicious vs benign) and a family head
(59 families). Uploaded files are parsed by malware_hybrid.isolated_pe in a
resource-limited child process and are never executed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from malware_hybrid.dataset import collate_samples
from malware_hybrid.inference_service import _load_pipeline
from malware_hybrid.isolated_pe import analyze_pe_isolated
from malware_hybrid.mappings import MappingRegistry
from malware_hybrid.static_dialect import adapt_static_report

import capabilities

MAX_PE_BYTES = 50 * 1024 * 1024
SUSPECT_THRESHOLD = 0.5
# Evidence kinds grouped the way an analyst reads a PE file.
GROUPS = {
    'Entropy & phân bố byte': {'file_entropy', 'byte_histogram', 'byte_entropy'},
    'Section (tên, entropy, kích thước, quyền)': {'section', 'section_entropy', 'section_size', 'section_flags',
                                                  'section_count'},
    'DLL được import': {'import_dll', 'import_dll_count'},
    'Hàm API được import': {'import_api', 'import_count'},
    'Header PE & data directory': {'pe_machine', 'pe_flag', 'file_type', 'pe_magic', 'pe_subsystem', 'entrypoint',
                                   'data_directory', 'file_size', 'overlay_size', 'export_count'},
    'Chuỗi ký tự trong file': {'string_stat', 'printable_histogram', 'string_category'},
    'Chữ ký số & hash (imphash, TLSH)': {'authenticode', 'imphash'},
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _shannon(data: bytes) -> float:
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256).astype(float)
    p = counts[counts > 0] / len(data)
    return float(-(p * np.log2(p)).sum())


class DetectorEngine:
    def __init__(self, root: Path, config_path: Path, device: str = 'cpu'):
        self.root = root
        self.config = json.loads(config_path.read_text(encoding='utf-8'))
        spec = self.config['model']
        path = root / spec['path']
        if path.stat().st_size != spec['bytes'] or _sha256_file(path) != spec['sha256']:
            raise ValueError('checkpoint does not match the pinned SHA-256')
        self.spec = spec
        self.pipe = _load_pipeline(path, device)
        self.model, self.tensorizer = self.pipe.model, self.pipe.tensorizer
        self.labels = [self.tensorizer.family_vocab.decode(i) for i in range(self.model.config.n_families)]
        self.malware_threshold = float(self.model.malware_threshold)
        self.mapping = MappingRegistry()

    # ------------------------------------------------------------------ model calls
    def _forward(self, report, attention: bool = False, disable_cross: bool = False):
        prepared = adapt_static_report(report, self.tensorizer)
        batch = collate_samples([self.tensorizer.encode(prepared)])
        batch = {k: (v.to(self.pipe.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        with torch.inference_mode():
            out = self.model(batch, return_attention=attention, disable_cross_branch_attention=disable_cross)
        malware = float(torch.sigmoid(out['malware_logits'])[0])
        family = torch.sigmoid(out['family_logits'])[0].cpu().numpy()
        return prepared, malware, family, out

    @staticmethod
    def _filtered(report, keep_kinds: set | None = None, drop_kinds: set | None = None, drop_hashes=False):
        clone = copy.deepcopy(report)
        clone.atomic_evidence = [e for e in clone.atomic_evidence
                                 if (keep_kinds is None or e.kind in keep_kinds)
                                 and (drop_kinds is None or e.kind not in drop_kinds)]
        if drop_hashes:
            clone.metadata['fuzzy_hashes'] = {}
        return clone

    def _malware_attention(self, prepared, out) -> tuple[list[dict], dict]:
        attention = out['attention']
        weights = attention['malware_to_evidence'].float().mean(dim=1)[0, 0].cpu().numpy() \
            if attention['malware_to_evidence'].dim() == 4 else attention['malware_to_evidence'].float()[0].reshape(-1).cpu().numpy()
        signature_items, static_items = self.tensorizer.evidence_groups(prepared)
        layout = attention['evidence_layout']
        names = ['modality:signature', 'modality:static', 'modality:dynamic']
        names += [f'signature:{i.token}' for i in signature_items] + ['<PAD>'] * (layout['signature'] - len(signature_items))
        names += [f'static:{i.token}' for i in static_items] + ['<PAD>'] * (layout['static'] - len(static_items))
        tokens = [{'token': n, 'weight': float(w)} for n, w in zip(names, weights)
                  if n != '<PAD>' and not n.startswith('modality:')]
        tokens.sort(key=lambda t: -t['weight'])
        modality = attention['malware_to_modality'].float()
        modality = modality.mean(dim=1)[0, 0] if modality.dim() == 4 else modality[0].reshape(-1)
        order = attention.get('modality_order', ['signature', 'static', 'dynamic'])
        return tokens[:20], {name: float(v) for name, v in zip(order, modality.cpu().numpy())}

    # ------------------------------------------------------------------ main entry
    def analyze(self, data: bytes, filename: str) -> dict:
        if not data or len(data) > MAX_PE_BYTES:
            raise ValueError('file must be between 1 byte and 50 MiB')
        timings = {}
        started = time.perf_counter()
        report = analyze_pe_isolated(data, max_file_size=MAX_PE_BYTES)
        timings['parse'] = time.perf_counter() - started

        started = time.perf_counter()
        result = self.pipe.predict(report)
        prepared, malware, family, out = self._forward(report, attention=True)
        _, malware_no_cross, family_no_cross, _ = self._forward(report, disable_cross=True)
        timings['model'] = time.perf_counter() - started

        started = time.perf_counter()
        def logit(p: float) -> float:
            p = min(max(p, 1e-7), 1 - 1e-7)
            return math.log(p / (1 - p))

        # Occlusion: remove one evidence group, keep everything else, re-score. The logit
        # difference is the group's contribution for this file (positive = pushes towards malware).
        groups = []
        for name, kinds in GROUPS.items():
            hashes = name.startswith('Chữ ký')
            present = sum(1 for e in report.atomic_evidence if e.kind in kinds)
            _, without, _, _ = self._forward(self._filtered(report, drop_kinds=kinds, drop_hashes=hashes))
            groups.append({'group': name, 'tokens': present, 'without': without,
                           'contribution': logit(malware) - logit(without)})
        groups.sort(key=lambda g: -g['contribution'])
        timings['evidence_groups'] = time.perf_counter() - started

        thresholds = getattr(self.model, 'family_thresholds', None) or {}
        families = sorted(({'label': l, 'probability': float(family[i]), 'threshold': float(thresholds.get(l, .5)),
                            'without_cross': float(family_no_cross[i])} for i, l in enumerate(self.labels)),
                          key=lambda f: -f['probability'])
        malware_tokens, malware_modality = self._malware_attention(prepared, out)

        structure = report.metadata.get('pe_structure') or {}
        sections = []
        for s in structure.get('sections') or []:
            flags = int(s.get('characteristics', 0))
            sections.append({'name': str(s.get('name', ''))[:32], 'entropy': float(s.get('entropy', 0.0)),
                             'raw_size': int(s.get('size_of_data', 0)), 'virtual_size': int(s.get('virtual_size', 0)),
                             'execute': bool(flags & 0x20000000), 'write': bool(flags & 0x80000000),
                             'code': bool(flags & 0x20)})
        imports = capabilities.collect_imports(structure)
        caps = capabilities.evaluate(structure, self.mapping)
        strings = [str(s) for s in (structure.get('strings') or [])]
        suspicious_strings = [s for s in strings if any(k in s.lower() for k in (
            'http://', 'https://', 'currentversion\\run', 'powershell', 'cmd.exe', 'vssadmin', 'schtasks',
            '.onion', 'bitcoin', 'reg add', 'hklm\\', 'hkcu\\'))][:40]
        meta = report.metadata
        decision = ('MÃ ĐỘC' if malware >= self.malware_threshold else
                    'NGHI NGỜ' if malware >= SUSPECT_THRESHOLD else 'KHÔNG CẢNH BÁO')
        return {
            'file': {'name': filename[:120], 'sha256': report.sample_hash, 'bytes': len(data),
                     'entropy': _shannon(data), 'pe32_plus': meta.get('pe32_plus'),
                     'is_dll': bool(int(structure.get('file_characteristics') or 0) & 0x2000),
                     'sections': sections, 'imports': imports, 'import_dlls': meta.get('import_dll_count'),
                     'import_count': meta.get('import_count'), 'imports_complete': meta.get('import_table_complete'),
                     'signed': meta.get('authenticode_present'), 'overlay': structure.get('overlay_size'),
                     'exports': structure.get('export_count'), 'resources': structure.get('resource_count'),
                     'imphash': (meta.get('fuzzy_hashes') or {}).get('imphash'),
                     'tlsh': (meta.get('fuzzy_hashes') or {}).get('tlsh'),
                     'suspicious_strings': suspicious_strings, 'string_count': len(strings),
                     'evidence_tokens': len(report.atomic_evidence), 'isolation': meta.get('parser_isolation')},
            'detection': {'malware_probability': malware, 'malware_probability_without_cross': malware_no_cross,
                          'threshold': self.malware_threshold, 'suspect_threshold': SUSPECT_THRESHOLD,
                          'decision': decision},
            'family': {'decision': result['family'], 'families': families[:10]},
            'coverage': result.get('model_input_coverage'),
            'groups': groups,
            'attention': {'malware_tokens': malware_tokens, 'malware_modality': malware_modality,
                          'signature_pool': result['attention_trace'].get('signature') or [],
                          'static_pool': result['attention_trace'].get('static') or [],
                          'cross_links': result['attention_trace'].get('cross_branch_evidence_links') or []},
            'capabilities': caps,
            'sensitive_imports': capabilities.sensitive_imports(structure),
            'timings': timings,
            'model': self.spec,
        }
