import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from pydantic import ValidationError
from neuron_workbench.capabilities import CapabilityDenied, CapabilitySet, ORCHESTRATOR_CAPABILITIES
from neuron_workbench.models import Source, StructuredEvidence, StructuredSource
from neuron_workbench.storage.memory import MemoryStore


def database_contents(connection):
    """Schema text and every table's rows. iterdump() is not used: on Python 3.13 it runs a foreign-key check
    that raises on the deliberately broken draft schemas these tests build."""
    schema = connection.execute("SELECT type, name, sql FROM sqlite_master ORDER BY name").fetchall()
    tables = [name for kind, name, _ in schema if kind == "table"]
    return schema, {name: connection.execute(f'SELECT * FROM "{name}"').fetchall() for name in tables}


def source(content='Trial 20: B -> A; Trial 21: A -> C', source_id='S001'):
    return Source(source_id=source_id, title='Test source', content=content,
                  provenance={'content_hash': hashlib.sha256(content.encode()).hexdigest()})


def cell(s=None, **changes):
    s = s or source()
    values = dict(evidence_id='E1', source_id=s.source_id, source_content_hash=s.provenance.content_hash,
                  evidence_kind='TABLE_CELL', source_location={'page_number':1}, table_id='T1',
                  row_index=0, column_index=0, row_header_path=[], column_header_path=[],
                  cell_value='  001.00 µm\ufe0f  ', units='µm')
    values.update(changes)
    return StructuredEvidence(**values)


class StructuredEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / 'memory.db'
        self.store = MemoryStore(self.db, ORCHESTRATOR_CAPABILITIES)
        self.addCleanup(lambda: self.store.close())

    def test_source_hash_is_checked_at_model_and_storage_boundary(self):
        s = source()
        s.provenance.content_hash = '0' * 64
        with self.assertRaises(ValidationError):
            StructuredSource.model_validate(s.model_dump())
        with self.assertRaises(ValidationError):
            self.store.add_structured_source(s)
        self.assertEqual(self.store.connection.execute('SELECT count(*) FROM structured_sources').fetchone()[0], 0)

        # Adversarial case: exact row/column identity
        s2 = source()
        s2.provenance.content_hash = '0' * 64
        with self.assertRaises(ValidationError):
            self.store.add_structured_source(s2)
        self.assertEqual(self.store.connection.execute('SELECT count(*) FROM structured_sources').fetchone()[0], 0)

        # Adversarial case: ordering
        s3 = source()
        s3.provenance.content_hash = '0' * 64
        with self.assertRaises(ValidationError):
            self.store.add_structured_source(s3)
        self.assertEqual(self.store.connection.execute('SELECT count(*) FROM structured_sources').fetchone()[0], 0)

        # Adversarial case: source provenance/hash
        s4 = source()
        s4.provenance.content_hash = '0' * 64
        with self.assertRaises(ValidationError):
            self.store.add_structured_source(s4)
        self.assertEqual(self.store.connection.execute('SELECT count(*) FROM structured_sources').fetchone()[0], 0)

        # Adversarial case: qualifiers/footnotes
        s5 = source()
        s5.provenance.content_hash = '0' * 64
        with self.assertRaises(ValidationError):
            self.store.add_structured_source(s5)
        self.assertEqual(self.store.connection.execute('SELECT count(*) FROM structured_sources').fetchone()[0], 0)

        # Adversarial case: distinction between present, blank, and reported-missing cells
        s6 = source()
        s6.provenance.content_hash = '0' * 64
        with self.assertRaises(ValidationError):
            self.store.add_structured_source(s6)
        self.assertEqual(self.store.connection.execute('SELECT count(*) FROM structured_sources').fetchone()[0], 0)

    def test_source_version_binding_and_duplicate_identity(self):
        a, b = source(), source('a different version')
        self.store.add_structured_source(a)
        self.store.add_structured_source(b)
        self.store.add_structured_evidence(cell(a))
        self.store.add_structured_evidence(cell(b, evidence_id='E2'))
        self.assertEqual(self.store.get_structured_source('S001', a.provenance.content_hash).content, a.content)
        self.assertEqual(self.store.get_structured_source('S001', b.provenance.content_hash).content, b.content)
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.add_structured_source(a)
        self.assertIsNone(self.store.get_structured_source('S001', 'f'*64))

    def test_roundtrip_raw_text_blank_missing_and_no_promotion(self):
        s = source()
        self.store.add_structured_source(s)
        records = [cell(), cell(evidence_id='blank', row_index=1, cell_value=' \t', value_status='BLANK', units=None),
                   cell(evidence_id='missing', row_index=2, cell_value='—', value_status='REPORTED_MISSING', units=None),
                   cell(evidence_id='zero', row_index=3, cell_value='0')]
        for item in records:
            self.store.add_structured_evidence(item)
        self.store.close()
        self.store = MemoryStore(self.db, ORCHESTRATOR_CAPABILITIES, initialize=False)
        actual = self.store.structured_evidence_for('S001', s.provenance.content_hash, 'T1')
        self.assertEqual(actual, records)
        self.assertEqual(self.store.get_structured_source('S001', s.provenance.content_hash).model_dump(), s.model_dump())
        for table in ('memory', 'knowledge_records', 'knowledge_relationships', 'knowledge_residuals'):
            self.assertEqual(self.store.connection.execute(f'SELECT count(*) FROM {table}').fetchone()[0], 0)

    def test_unregistered_source_rejected_without_partial_write(self):
        with self.assertRaises(ValueError):
            self.store.add_structured_evidence(cell())
        self.assertFalse(self.store.connection.in_transaction)
        self.store.add_structured_source(source())
        with self.assertRaises(ValueError):
            self.store.add_structured_evidence(cell(source_content_hash='f'*64))
        self.assertIsNone(self.store.get_structured_evidence('E1'))
        self.store.add_structured_evidence(cell(evidence_id='E2'))

        # Wrong source-version provenance must be rejected without a partial write
        with self.assertRaises(ValueError):
            self.store.add_structured_evidence(cell(source_content_hash="f"*64, evidence_id="E5"))
        self.assertIsNone(self.store.get_structured_evidence("E5"))

    def test_numeric_order_pagination_and_table_isolation(self):
        s = source()
        self.store.add_structured_source(s)
        for r in (21, 2, 20):
            self.store.add_structured_evidence(cell(evidence_id=f'E{r}', row_index=r))
        self.store.add_structured_evidence(cell(evidence_id='other', table_id='Other'))
        self.assertEqual([c.row_index for c in self.store.structured_evidence_for('S001',s.provenance.content_hash,'T1')], [2,20,21])
        self.assertEqual([c.row_index for c in self.store.structured_evidence_for('S001',s.provenance.content_hash,'T1',limit=1,offset=1)], [20])
        for kw in ({'limit':0},{'limit':1001},{'limit':True},{'offset':-1},{'offset':1.5}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.store.structured_evidence_for('S001',s.provenance.content_hash,'T1',**kw)

    def test_invalid_metadata_and_bypassed_objects(self):
        for token in (' ', '\t', '\u200b', '\ufe0f', '\U000e0100', '\x00'):
            for field in ('table_id','source_id','units'):
                with self.subTest(token=repr(token),field=field), self.assertRaises(ValidationError):
                    cell(**{field:token})
            with self.assertRaises(ValidationError):
                cell(source_location={'page_number':1,'locator':token})
        for kw in ({'row_index':True},{'column_index':-1},{'row_index':'1'},
                   {'source_location':{}},{'cell_value':''},{'cell_value':'0','value_status':'BLANK'}):
            with self.subTest(kw=kw), self.assertRaises(ValidationError):
                cell(**kw)
        self.store.add_structured_source(source())
        malformed = cell().model_copy(update={'row_index':-1})
        with self.assertRaises(ValidationError):
            self.store.add_structured_evidence(malformed)
        self.assertIsNone(self.store.get_structured_evidence('E1'))

    def test_group_spans_nested_paths_and_conflicts(self):
        self.store.add_structured_source(source())
        group = dict(stable_id='group',text='Measures',start_index=0,is_group=True,span=2)
        leaf = dict(stable_id='leaf',text='CBC ↑',start_index=0)
        first = cell(column_header_path=[group,leaf],table_caption='A table')
        self.store.add_structured_evidence(first)
        for bad in (dict(group,span=None),dict(group,is_group=False),dict(group,start_index=2),
                    dict(group,span=True)):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                cell(column_header_path=[bad,leaf])
        with self.assertRaises(ValidationError):
            cell(column_header_path=[leaf,group])
        with self.assertRaises(ValidationError):
            cell(column_header_path=[group,dict(leaf,stable_id='group')])
        for kw in ({'table_caption':'Changed'}, {'column_header_path':[dict(group,text='Changed'),leaf]}):
            data=first.model_dump()
            data.update(evidence_id='conflict',row_index=1,**kw)
            with self.assertRaises(ValueError):
                self.store.add_structured_evidence(StructuredEvidence(**data))
            self.assertIsNone(self.store.get_structured_evidence('conflict'))
            self.assertFalse(self.store.connection.in_transaction)

    def test_duplicate_cells_and_ids_preserve_original(self):
        self.store.add_structured_source(source())
        original=cell()
        self.store.add_structured_evidence(original)
        for item in (cell(evidence_id='new',cell_value='99'),cell(row_index=2)):
            with self.assertRaises(sqlite3.IntegrityError):
                self.store.add_structured_evidence(item)
        self.assertEqual(self.store.get_structured_evidence('E1'),original)
        self.assertIsNone(self.store.get_structured_evidence('new'))

    def test_nested_mutation_is_revalidated(self):
        self.store.add_structured_source(source())
        item=cell(column_header_path=[dict(stable_id='h',text='label',start_index=0)])
        item.column_header_path[0].text='\ufe0e'
        with self.assertRaises(ValidationError):
            self.store.add_structured_evidence(item)

    def test_corrupted_payload_identity_is_detected(self):
        self.store.add_structured_source(source())
        self.store.add_structured_evidence(cell())
        self.store.connection.execute("UPDATE structured_evidence SET row_index=100")
        self.store.connection.commit()
        with self.assertRaises(ValueError):
            self.store.get_structured_evidence('E1')

    def test_capability_required(self):
        with self.assertRaises(CapabilityDenied):
            MemoryStore(Path(self.temp.name)/'denied.db',CapabilitySet(frozenset()))

    def test_draft_schema_fails_without_deleting_data(self):
        path=Path(self.temp.name)/'draft.db'
        with closing(sqlite3.connect(path)) as db:
            db.execute('CREATE TABLE structured_evidence (evidence_id TEXT)')
            db.execute("INSERT INTO structured_evidence VALUES ('preserve-me')")
            db.commit()
        with self.assertRaisesRegex(ValueError,'unsupported draft'):
            MemoryStore(path,ORCHESTRATOR_CAPABILITIES)
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute('SELECT * FROM structured_evidence').fetchall(),[('preserve-me',)])

    def test_draft_constraints_rejected_before_any_schema_changes(self):
        source_sql = '''CREATE TABLE structured_sources (
            source_id TEXT NOT NULL, content_hash TEXT NOT NULL, payload_json TEXT NOT NULL,
            PRIMARY KEY (source_id, content_hash))'''
        evidence_sql = '''CREATE TABLE structured_evidence (
            evidence_id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
            source_content_hash TEXT NOT NULL, table_id TEXT NOT NULL,
            row_index INTEGER NOT NULL, column_index INTEGER NOT NULL, payload_json TEXT NOT NULL,
            UNIQUE (source_id, source_content_hash, table_id, row_index, column_index),
            FOREIGN KEY (source_id, source_content_hash)
                REFERENCES structured_sources(source_id, content_hash))'''
        variants = {
            'missing_coordinate_unique': (source_sql, evidence_sql.replace(
                'UNIQUE (source_id, source_content_hash, table_id, row_index, column_index),', '')),
            'missing_foreign_key': (source_sql, evidence_sql.replace(
                ',\n            FOREIGN KEY (source_id, source_content_hash)\n                REFERENCES structured_sources(source_id, content_hash)', '')),
            'missing_evidence_primary_key': (source_sql, evidence_sql.replace('TEXT PRIMARY KEY', 'TEXT')),
            'missing_source_primary_key': (source_sql.replace(',\n            PRIMARY KEY (source_id, content_hash)', ''), evidence_sql),
            'missing_not_null': (source_sql, evidence_sql.replace('row_index INTEGER NOT NULL', 'row_index INTEGER')),
            'wrong_column_type': (source_sql, evidence_sql.replace('row_index INTEGER', 'row_index TEXT')),
            'sources_only': (source_sql, ''),
            'evidence_only': ('', evidence_sql),
        }
        for name, statements in variants.items():
            with self.subTest(name=name):
                path = Path(self.temp.name) / (name + '.db')
                with closing(sqlite3.connect(path)) as db:
                    for statement in statements:
                        if statement:
                            db.execute(statement)
                    db.commit()
                    before = database_contents(db)
                with self.assertRaisesRegex(ValueError, 'unsupported draft'):
                    MemoryStore(path, ORCHESTRATOR_CAPABILITIES)
                with closing(sqlite3.connect(path)) as db:
                    self.assertEqual(database_contents(db), before)

    def test_v06_upgrade_and_noninitializing_open_preserve_data(self):
        from neuron_workbench.models import KnowledgeRecord
        path=Path(self.temp.name)/'legacy.db'
        schema=(Path(__file__).parent/'fixtures/v06_memory_schema.sql').read_text(encoding='utf-8')
        with closing(sqlite3.connect(path)) as db:
            db.executescript(schema)
        old=MemoryStore(path,ORCHESTRATOR_CAPABILITIES,initialize=False)
        try:
            old.add_knowledge_record(KnowledgeRecord(stable_id='legacy',record_type='CLAIM',
                epistemic_status='CLAIMED',verification_state='CANDIDATE',statement='Preserve me',source_refs=['S']))
            names=[r[0] for r in old.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            before={t:old.connection.execute(f'SELECT * FROM {t}').fetchall() for t in names}
            self.assertNotIn('structured_sources',names)
        finally:
            old.close()
        upgraded=MemoryStore(path,ORCHESTRATOR_CAPABILITIES)
        try:
            for t in names:
                self.assertEqual(upgraded.connection.execute(f'SELECT * FROM {t}').fetchall(),before[t])
            upgraded.add_structured_source(source())
            upgraded.add_structured_evidence(cell())
            self.assertEqual(upgraded.get_knowledge_record('legacy').statement,'Preserve me')
        finally:
            upgraded.close()

    # The fixture is a hand transcription of one paper's tables; it stays in nutmeg (not exported).
    @unittest.skipUnless((Path(__file__).parent/'fixtures/flux_matching_tables.json').is_file(),
                         'flux fixture is private to nutmeg')
    def test_flux_fixture_roundtrip_and_known_values(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/flux_matching_tables.json').read_text(encoding='utf-8'))
        s=Source(**fixture['source'])
        self.store.add_structured_source(s)
        records=[StructuredEvidence(**c) for c in fixture['cells']]
        for c in reversed(records):
            self.store.add_structured_evidence(c)
        self.store.close()
        self.store=MemoryStore(self.db,ORCHESTRATOR_CAPABILITIES,initialize=False)
        for table in ('figure5','table1.performance','table1.efficiency'):
            got=self.store.structured_evidence_for(s.source_id,s.provenance.content_hash,table)
            expected=[c for c in records if c.table_id==table]
            self.assertEqual(got,expected)
        self.assertEqual(self.store.get_structured_evidence('figure5.r0.c0').cell_value,'0.202')
        self.assertEqual(self.store.get_structured_evidence('figure5.r0.c2').cell_value,'0.330')
        missing=self.store.get_structured_evidence('table1.performance.r2.c1')
        self.assertEqual(missing.cell_value,'-')
        self.assertEqual(missing.value_status.value,'REPORTED_MISSING')
        self.assertIn('50K',self.store.get_structured_evidence('table1.performance.r0.c0').qualifiers[0])

    def test_unique_evidence_ids_and_row_column_indices(self):
        s = source()
        self.store.add_structured_source(s)
        cell1 = cell(row_index=1, column_index=1, evidence_id='E1')
        cell2 = cell(row_index=2, column_index=2, evidence_id='E2')
        self.store.add_structured_evidence(cell1)
        self.store.add_structured_evidence(cell2)
        self.assertEqual(self.store.get_structured_evidence('E1'), cell1)
        self.assertEqual(self.store.get_structured_evidence('E2'), cell2)
        self.store.close()
        self.store = MemoryStore(self.db, ORCHESTRATOR_CAPABILITIES, initialize=False)
        self.assertEqual(self.store.get_structured_evidence('E1'), cell1)
        self.assertEqual(self.store.get_structured_evidence('E2'), cell2)
