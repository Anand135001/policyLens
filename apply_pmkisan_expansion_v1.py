from pathlib import Path
import json, shutil

BASE = Path('evals/datasets/reliability_v1')
EP, CP, VP = BASE/'evidence.jsonl', BASE/'cases.jsonl', BASE/'versions.jsonl'

# Printed-page annotations are provisional; verify them against parsed chunk metadata.
V = {
 'pmkisan_2019_06_21': ('2019-07-01', {
  'benefit':(2,1,'Rs.6000/- per year is released by the Central Government online directly into the bank accounts of the eligible farmers under Direct Benefit Transfer mode'),
  'family':(3,1,'a family comprising of husband, wife and minor children who own cultivable land as per land records of the concerned State/UT'),
  'pension':('4.1',3,'whose monthly pension is Rs.10,000/-or more'),
  'income_tax':('4.1',3,'All Persons who paid Income Tax in last assessment year.'),
  'cutoff':('5.2',2,'cut-off date for determination of eligibility of beneficiaries under the scheme shall be 01.02.2019'),
  'succession':('5.3.3',3,'the family of the successors would be entitled to the benefits, if otherwise eligible as per scheme guidelines'),
  'transfer':('5.3.3',3,'the transferee will not be eligible under the Scheme'),
  'trimester':('5.4',4,'shall be entitled to receive benefit for that trimester and for further installments pertaining to the subsequent trimesters for that financial year'),
  'database':('6.1',5,'capturing the Name, Age, Gender, Category (SC/ST), Aadhaar Number, Bank Account Number and the Mobile Number of the beneficiaries'),
  'consent':('6.2',6,'the consent of the beneficiaries should be taken for using the Aadhaar number'),
  'land_records':('6.3',6,'the land records are clear and updated'),
  'village_list':('6.4',6,'Farmers’ families who are eligible but have been excluded should be provided an opportunity to represent their case'),
  'grievance':('7.2',6,'disposed off on merit preferably within two weeks time'),
  'portal_optional':('9.3',7,'Father name, Address, Mobile Number, Date of Birth/Age, Farm-Size in Hectare, Survey Number, Khasra Number'),
  'installments':('10.1',9,'three installments of Rs.2000/- each every 4-month / trimester, i.e. April-July, August-November and December-March'),
 }),
 'pmkisan_2020_03_29': ('2020-04-01', {
  'benefit':(2,1,'Rs.6000/- per year is released by the Central Government online directly into the bank accounts of the eligible farmers under Direct Benefit Transfer mode'),
  'family':(3,1,'a family comprising of husband, wife and minor children who owns cultivable land as per land records of the concerned State/UT'),
  'pension':('4.1',3,'whose monthly pension is Rs.10,000/- or more'),
  'income_tax':('4.1',3,'All Persons who paid Income Tax in last assessment year.'),
  'cutoff':('5.2',2,'cut-off date for determination of eligibility of beneficiaries under the scheme shall be 01.02.2019'),
  'succession':('5.3.3',3,'the family of the successors would be entitled to the benefits, if otherwise eligible as per scheme guidelines'),
  'transfer':('5.3.3',3,'the transferee will not be eligible under the Scheme'),
  'trimester':('5.4',4,'shall be entitled to receive benefit for that trimester and for further installments pertaining to the subsequent trimesters for that financial year'),
  'database':('6.1',6,'capturing the Name, Age, Gender, Category (SC/ST), Aadhaar Number, Bank Account Number and the Mobile Number of the beneficiaries'),
  'consent':('6.2',6,'the consent of the beneficiaries should be taken for using the Aadhaar number'),
  'land_records':('6.3',6,'the land records are clear and updated'),
  'village_list':('6.4',6,'Farmers’ families who are eligible but have been excluded should be provided an opportunity to represent their case'),
  'grievance':('7.2',6,'disposed off on merit preferably within two weeks time'),
  'portal_optional':('9.3',8,'Father name, Address, Mobile Number, Date of Birth/Age, Farm-Size in Hectare, Survey Number, Khasra Number'),
  'installments':('10.1',10,'three installments of Rs.2000/- each every 4-month / trimester, i.e. April-July, August-November and December-March'),
 })
}

FACT_META = {
 'benefit':('annual_income_support', 'Rs.6000 per year, paid directly to eligible farmers’ bank accounts through Direct Benefit Transfer'),
 'family':('farmer_family_definition', 'Husband, wife and minor children who own cultivable land as per State/UT land records'),
 'pension':('pensioner_exclusion_threshold', 'Retired pensioners with monthly pension of Rs.10000 or more are excluded, except the stated MTS/Class IV/Group D category'),
 'income_tax':('income_tax_exclusion', 'Persons who paid income tax in the last assessment year are excluded'),
 'cutoff':('eligibility_cutoff_date', '2019-02-01'),
 'succession':('inheritance_after_death', 'Successor family may receive benefits if otherwise eligible under the scheme'),
 'transfer':('non_death_land_transfer', 'Transferee is not eligible after sale/partition/gift transfer after 2019-02-01'),
 'trimester':('trimester_upload_entitlement', 'A beneficiary uploaded in a trimester is entitled for that trimester and subsequent installments in that financial year'),
 'database':('state_beneficiary_database_fields', 'Name, Age, Gender, Category (SC/ST), Aadhaar Number, Bank Account Number and Mobile Number'),
 'consent':('aadhaar_verification_consent', 'Self-declaration must include consent to use Aadhaar information to verify eligibility'),
 'land_records':('land_record_quality', 'Land records should be clear and updated; digitization and linkage with Aadhaar and bank details should be expedited'),
 'village_list':('village_publication_and_representation', 'Eligible lists are published at village level and excluded eligible families may represent their case'),
 'grievance':('grievance_disposal_timeline', 'Grievances should be disposed of on merit preferably within two weeks'),
 'portal_optional':('portal_optional_attributes', 'Optional portal attributes include father name, address, mobile number, date of birth/age, farm size, survey number and Khasra number'),
 'installments':('installment_schedule', 'Three installments of Rs.2000 each in four-month trimesters: April-July, August-November and December-March'),
}

TEMPLATES = [
 ('annual_support_installments', 'Under the {label} PM-KISAN guidelines, what is the annual benefit and how is it divided into installments?', 'Rs.6000 per year', ['benefit','installments']),
 ('family_definition', 'How do the {label} PM-KISAN guidelines define a landholder farmer’s family?', 'husband, wife and minor children', ['family']),
 ('pensioner_exclusion', 'What monthly pension threshold places a retired pensioner in the PM-KISAN exclusion category?', 'Rs.10,000', ['pension']),
 ('income_tax_exclusion', 'Are people who paid income tax in the last assessment year eligible for PM-KISAN benefits?', 'paid Income Tax in last assessment year', ['income_tax']),
 ('eligibility_cutoff', 'What cutoff date is used to determine PM-KISAN beneficiary eligibility?', '01 February 2019', ['cutoff']),
 ('inheritance_after_death', 'What happens to PM-KISAN eligibility when cultivable land ownership changes because the landowner dies?', 'successors would be entitled to the benefits', ['succession']),
 ('non_death_transfer', 'Can a person who receives cultivable land through sale, partition or gift after 1 February 2019 become eligible as the transferee?', 'transferee will not be eligible', ['transfer']),
 ('trimester_upload', 'If a State uploads a farmer during a particular four-month period, which installments can that farmer receive in that financial year?', 'that trimester', ['trimester']),
 ('state_database_fields', 'Which details must the State include when preparing the village-level database of eligible PM-KISAN farmer families?', 'Aadhaar Number, Bank Account Number', ['database']),
 ('aadhaar_consent', 'What Aadhaar-related consent should be included in a beneficiary’s self-declaration?', 'consent of the beneficiaries', ['consent']),
 ('land_record_quality', 'What do the guidelines require States to do about land records used to identify beneficiaries?', 'land records are clear and updated', ['land_records']),
 ('village_publication', 'Where should eligible PM-KISAN beneficiary lists be published?', 'village level', ['village_list']),
 ('grievance_timeline', 'Within what preferred period should PM-KISAN grievances and complaints be disposed of?', 'two weeks', ['grievance']),
 ('portal_optional_attributes', 'Is a beneficiary’s mobile number an essential field for transfer of PM-KISAN money, or is it optional?', 'optional', ['portal_optional']),
]

UNANSWERABLE = [
 ('crop_insurance_premium', 'What percentage of crop-insurance premium must a farmer pay under PM-KISAN?'),
 ('exact_installment_date', 'What exact calendar date is guaranteed for the next PM-KISAN installment to reach an individual beneficiary?'),
]


def read_jsonl(path):
    if not path.exists(): raise FileNotFoundError(path)
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]

def write_jsonl(path, rows):
    path.write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in rows) + '\n', encoding='utf-8')

def main():
    versions = read_jsonl(VP)
    vkeys = {x.get('version_key') for x in versions}
    missing = set(V) - vkeys
    if missing: raise SystemExit(f'Missing version keys in versions.jsonl: {sorted(missing)}')
    evidence, cases = read_jsonl(EP), read_jsonl(CP)
    e_by_id, c_by_id = {x['evidence_id']: x for x in evidence}, {x['case_id']: x for x in cases}
    additions_e, additions_c = [], []
    ids_by_version = {key:{} for key in V}

    for version_key, (as_of, entries) in V.items():
        for fact_key, (section, page, quote) in entries.items():
            evidence_id = f'{fact_key}_{version_key}'
            ids_by_version[version_key][fact_key] = evidence_id
            fact_name, fact_value = FACT_META[fact_key]
            row = {'evidence_id': evidence_id, 'version_key': version_key,
                   'section': str(section), 'page_number': page, 'quote': quote,
                   'fact_key': fact_name, 'fact_value': fact_value}
            prior = e_by_id.get(evidence_id)
            if prior is None: additions_e.append(row)
            elif prior != row: raise SystemExit(f'Existing evidence ID has different content: {evidence_id}')

    for version_key, (as_of, _) in V.items():
        y = '2019' if '2019' in version_key else '2020'
        label = 'June 2019' if y == '2019' else 'March 2020'
        for slug, question, expected, gold_keys in TEMPLATES:
            case_id = f'pmkisan_{y}_{slug}'
            row = {'case_id': case_id, 'question': question.format(label=label),
                   'as_of_date': as_of, 'answerable': True, 'expected_answer': expected,
                   'expected_version_keys': [version_key],
                   'gold_evidence_ids': [ids_by_version[version_key][k] for k in gold_keys],
                   'stale_evidence_ids': [], 'failure_tags': []}
            prior = c_by_id.get(case_id)
            if prior is None: additions_c.append(row)
            elif prior != row: raise SystemExit(f'Existing case ID has different content: {case_id}')
        for slug, question in UNANSWERABLE:
            case_id = f'pmkisan_{y}_unanswerable_{slug}'
            row = {
                'case_id': case_id,
                'question': question,
                'as_of_date': as_of,
                'answerable': False,
                'expected_answer': None,
                'expected_version_keys': [],
                'gold_evidence_ids': [],
                'stale_evidence_ids': [],
                'failure_tags': ['unanswerable', 'out_of_scope'],
            }
            prior = c_by_id.get(case_id)
            if prior is None: additions_c.append(row)
            elif prior != row: raise SystemExit(f'Existing case ID has different content: {case_id}')

    all_ids = set(e_by_id) | {x['evidence_id'] for x in additions_e}
    for case in cases + additions_c:
        for evidence_id in case.get('gold_evidence_ids', []) + case.get('stale_evidence_ids', []):
            if evidence_id not in all_ids: raise SystemExit(f'{case["case_id"]} references missing evidence: {evidence_id}')

    if not additions_e and not additions_c:
        print('Expansion already applied.'); print(f'Evidence: {len(evidence)}; Cases: {len(cases)}'); return
    shutil.copy2(EP, EP.with_name('evidence.before_pmkisan_expansion_v1.bak'))
    shutil.copy2(CP, CP.with_name('cases.before_pmkisan_expansion_v1.bak'))
    write_jsonl(EP, evidence + additions_e)
    write_jsonl(CP, cases + additions_c)
    print('PM-KISAN expansion v1 applied.')
    print(f'New evidence annotations: {len(additions_e)}')
    print(f'New benchmark cases: {len(additions_c)}')
    print(f'Total evidence records: {len(evidence) + len(additions_e)}')
    print(f'Total benchmark cases: {len(cases) + len(additions_c)}')
    print('Backups created with suffix .before_pmkisan_expansion_v1.bak')
    print('Page annotations use PDF page labels and must be checked against parsed chunk.page_numbers.')
    print('Update scorer handling for answerable=false cases before averaging retrieval metrics.')

if __name__ == '__main__': main()
