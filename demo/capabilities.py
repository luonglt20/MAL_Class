"""Static capability indicators for a PE file, mapped to ATT&CK -> MBC -> NIST.

These are capabilities suggested by imports, sections and strings (capa-style), not
behaviour observed at runtime: the sample is never executed. Each rule records the exact
imports/strings/sections that triggered it.
"""
from __future__ import annotations

import re

from malware_hybrid.mappings import MappingRegistry

PACKER_SECTIONS = {'upx0', 'upx1', 'upx2', '.aspack', '.adata', '.petite', '.mpress1', '.mpress2', '.nsp0', '.nsp1',
                   '.nsp2', 'themida', '.themida', '.vmp0', '.vmp1', '.vmp2', '.enigma1', '.enigma2', '.packed', 'pec2'}
# Crosswalk entries for techniques that only static analysis adds (research crosswalk, informative).
EXTRA_MAPPING = {
    'T1027.002': {'name': 'Software Packing', 'mbc': ['F0001'], 'csf': ['DE.CM-09'], 'sp': ['SI-3', 'SI-4']},
    'T1622': {'name': 'Debugger Evasion', 'mbc': ['B0001'], 'csf': ['DE.CM-09'], 'sp': ['SI-4']},
}
SENSITIVE_APIS = {
    'virtualallocex', 'writeprocessmemory', 'createremotethread', 'createremotethreadex', 'ntcreatethreadex',
    'rtlcreateuserthread', 'queueuserapc', 'setthreadcontext', 'ntqueueapcthread', 'ntunmapviewofsection',
    'openprocess', 'setwindowshookex', 'getasynckeystate', 'urldownloadtofile', 'internetopenurl', 'internetreadfile',
    'winhttpopen', 'winhttpsendrequest', 'httpsendrequest', 'internetconnect', 'regsetvalueex', 'regcreatekeyex',
    'createservice', 'startservice', 'createtoolhelp32snapshot', 'process32first', 'process32next', 'cryptencrypt',
    'bcryptencrypt', 'isdebuggerpresent', 'checkremotedebuggerpresent', 'ntqueryinformationprocess', 'bitblt',
    'getprocaddress', 'loadlibrary', 'virtualprotect', 'virtualalloc', 'shellexecute', 'winexec', 'createprocess',
    'adjusttokenprivileges', 'netuserenum', 'getadaptersinfo',
}


def _base(name: str) -> str:
    value = name.lower()
    for suffix in ('exa', 'exw', 'a', 'w'):
        if value.endswith(suffix) and len(value) > len(suffix) + 3:
            trimmed = value[: -len(suffix)] + ('ex' if suffix.startswith('ex') else '')
            return trimmed
    return value


def collect_imports(structure: dict) -> list[dict]:
    rows = []
    for entry in structure.get('imports') or []:
        for function in entry.get('functions') or []:
            rows.append({'dll': str(entry.get('dll', ''))[:80], 'api': str(function)[:80], 'base': _base(str(function))})
    return rows


def evaluate(structure: dict, mapping: MappingRegistry) -> list[dict]:
    imports = collect_imports(structure)
    names = {row['base'] for row in imports}
    raw = {row['api'] for row in imports}
    strings = [str(s) for s in (structure.get('strings') or [])][:5000]
    joined = '\n'.join(strings).lower()

    def present(*candidates):
        return sorted({api for api in raw if _base(api) in candidates})

    found: list[tuple[str, str, list[str]]] = []  # (technique, strength, evidence)

    writers = present('writeprocessmemory')
    starters = present('createremotethread', 'createremotethreadex', 'ntcreatethreadex', 'rtlcreateuserthread',
                       'queueuserapc', 'setthreadcontext', 'ntqueueapcthread')
    openers = present('virtualallocex', 'ntallocatevirtualmemory', 'ntmapviewofsection', 'openprocess',
                      'ntunmapviewofsection')
    if writers and starters and openers:
        found.append(('T1055', 'mạnh', writers + starters + openers))
    hooks = present('setwindowshookex', 'getasynckeystate', 'getkeyboardstate')
    if hooks:
        found.append(('T1056.001', 'mạnh' if 'setwindowshookex' in names else 'yếu', hooks))
    if present('bitblt') and present('getdc', 'getwindowdc', 'createcompatibledc'):
        found.append(('T1113', 'trung bình', present('bitblt', 'getdc', 'getwindowdc', 'createcompatibledc')))
    download = present('urldownloadtofile', 'urldownloadtocachefile')
    if download or (present('internetopenurl') and present('internetreadfile')):
        found.append(('T1105', 'mạnh', download or present('internetopenurl', 'internetreadfile')))
    web = present('internetopen', 'internetconnect', 'httpopenrequest', 'httpsendrequest', 'winhttpopen',
                  'winhttpconnect', 'winhttpsendrequest')
    if web:
        found.append(('T1071.001', 'trung bình', web))
    run_key = [s for s in strings if re.search(r'currentversion\\run|\\start menu\\programs\\startup', s, re.I)][:3]
    if run_key:
        found.append(('T1547.001', 'mạnh' if present('regsetvalueex') else 'trung bình',
                      run_key + present('regsetvalueex')))
    registry = present('regsetvalueex', 'regcreatekeyex', 'regdeletevalue', 'regdeletekey')
    if registry:
        found.append(('T1112', 'trung bình', registry))
    if present('createservice'):
        found.append(('T1543.003', 'mạnh', present('createservice', 'openscmanager')))
    if present('startservice'):
        found.append(('T1569.002', 'trung bình', present('startservice', 'openscmanager')))
    snapshot = present('createtoolhelp32snapshot') and present('process32first', 'process32next')
    if snapshot or present('enumprocesses'):
        found.append(('T1057', 'trung bình', present('createtoolhelp32snapshot', 'process32first', 'process32next',
                                                     'enumprocesses')))
    sysinfo = present('getsysteminfo', 'getnativesysteminfo', 'getversionex', 'getcomputername', 'rtlgetversion')
    if sysinfo:
        found.append(('T1082', 'yếu', sysinfo))
    if present('findfirstfile', 'findfirstfileex') and present('findnextfile'):
        found.append(('T1083', 'yếu', present('findfirstfile', 'findfirstfileex', 'findnextfile')))
    netcfg = present('getadaptersinfo', 'getadaptersaddresses', 'getnetworkparams')
    if netcfg:
        found.append(('T1016', 'trung bình', netcfg))
    accounts = present('netuserenum', 'netlocalgroupgetmembers', 'netusergetinfo')
    if accounts:
        found.append(('T1087.001', 'trung bình', accounts))
    if 'powershell' in joined:
        found.append(('T1059.001', 'trung bình', [s for s in strings if 'powershell' in s.lower()][:3]))
    crypto = present('cryptencrypt', 'bcryptencrypt', 'cryptgenkey', 'cryptimportkey')
    if crypto and present('findfirstfile', 'findfirstfileex') and present('findnextfile'):
        found.append(('T1486', 'yếu', crypto + present('findfirstfile', 'findnextfile')))
    sections = structure.get('sections') or []
    packed = [f"{s.get('name')} (entropy {float(s.get('entropy', 0)):.2f})" for s in sections
              if float(s.get('entropy', 0)) >= 7.2 and int(s.get('size_of_data', 0)) > 1024]
    packer_names = [str(s.get('name')) for s in sections if str(s.get('name', '')).lower() in PACKER_SECTIONS]
    stub = len(imports) <= 8 and present('loadlibrary', 'loadlibraryex') and present('getprocaddress')
    if packed or packer_names or stub:
        evidence = packer_names + packed + (['bảng import rất ngắn + LoadLibrary/GetProcAddress'] if stub else [])
        found.append(('T1027.002', 'mạnh' if packer_names else 'trung bình', evidence))
    debugger = present('isdebuggerpresent', 'checkremotedebuggerpresent', 'ntqueryinformationprocess',
                       'outputdebugstring')
    if debugger:
        found.append(('T1622', 'yếu', debugger))

    results = []
    for technique, strength, evidence in found:
        if technique in EXTRA_MAPPING:
            extra = EXTRA_MAPPING[technique]
            name, mbc, csf, sp = extra['name'], extra['mbc'], extra['csf'], extra['sp']
        else:
            mapped = mapping.as_dict(technique)
            name = mapped['attack'].get('name', technique)
            mbc, csf, sp = mapped.get('mbc', []), mapped['nist'].get('csf_2_0', []), mapped['nist'].get('sp_800_53_r5', [])
        results.append({'technique': technique, 'name': name, 'strength': strength, 'mbc': mbc,
                        'nist_csf': csf, 'nist_sp800_53': sp, 'evidence': [str(e)[:120] for e in evidence][:8]})
    order = {'mạnh': 0, 'trung bình': 1, 'yếu': 2}
    return sorted(results, key=lambda r: (order[r['strength']], r['technique']))


def sensitive_imports(structure: dict) -> list[dict]:
    return [row for row in collect_imports(structure) if row['base'] in SENSITIVE_APIS]
