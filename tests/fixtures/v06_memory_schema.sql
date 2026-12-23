-- Exact schema from d567cba, preserved for additive upgrade regression.

            CREATE TABLE IF NOT EXISTS memory (
                id TEXT PRIMARY KEY,
                type TEXT NOT NULL,
                statement TEXT NOT NULL,
                why TEXT NOT NULL,
                project TEXT NOT NULL,
                source_run_id TEXT NOT NULL,
                source_claim_id TEXT,
                provenance_json TEXT NOT NULL,
                confidence REAL NOT NULL,
                importance REAL NOT NULL,
                created_at TEXT NOT NULL,
                last_used_at TEXT,
                decay_policy TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                id UNINDEXED, statement, why, content='memory', content_rowid='rowid'
            );
            CREATE TRIGGER IF NOT EXISTS memory_ai AFTER INSERT ON memory BEGIN
                INSERT INTO memory_fts(rowid, id, statement, why)
                VALUES (new.rowid, new.id, new.statement, new.why);
            END;
            CREATE TABLE IF NOT EXISTS knowledge_records (
                stable_id TEXT PRIMARY KEY,
                record_type TEXT NOT NULL,
                epistemic_status TEXT NOT NULL,
                verification_state TEXT NOT NULL,
                statement TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                source_refs_json TEXT NOT NULL,
                evidence_refs_json TEXT NOT NULL,
                producing_run_id TEXT,
                verification_ref TEXT,
                verification_reason TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS knowledge_relationships (
                stable_id TEXT PRIMARY KEY,
                source_record_id TEXT NOT NULL,
                target_record_id TEXT NOT NULL,
                relationship_type TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                producing_run_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_record_id) REFERENCES knowledge_records(stable_id),
                FOREIGN KEY (target_record_id) REFERENCES knowledge_records(stable_id)
            );
            CREATE INDEX IF NOT EXISTS knowledge_relationships_source
            ON knowledge_relationships(source_record_id);
            CREATE INDEX IF NOT EXISTS knowledge_relationships_target
            ON knowledge_relationships(target_record_id);
            CREATE TABLE IF NOT EXISTS knowledge_residuals (
                stable_id TEXT PRIMARY KEY,
                residual_type TEXT NOT NULL,
                statement TEXT NOT NULL,
                source_refs_json TEXT NOT NULL,
                evidence_refs_json TEXT NOT NULL,
                producing_run_id TEXT,
                verification_ref TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS knowledge_residual_records (
                residual_id TEXT NOT NULL,
                record_id TEXT NOT NULL,
                PRIMARY KEY (residual_id, record_id),
                FOREIGN KEY (residual_id) REFERENCES knowledge_residuals(stable_id),
                FOREIGN KEY (record_id) REFERENCES knowledge_records(stable_id)
            );
            CREATE INDEX IF NOT EXISTS knowledge_residual_records_record
            ON knowledge_residual_records(record_id);
            CREATE TABLE IF NOT EXISTS metric_definitions (
                stable_id TEXT PRIMARY KEY,
                metric_name TEXT NOT NULL,
                display_units TEXT NOT NULL,
                canonical_units TEXT NOT NULL,
                scale_type TEXT NOT NULL,
                denominator_meaning TEXT NOT NULL,
                improvement_direction TEXT NOT NULL,
                limitations TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS measurement_observations (
                stable_id TEXT PRIMARY KEY,
                metric_definition_id TEXT NOT NULL,
                knowledge_record_id TEXT NOT NULL,
                value_text TEXT NOT NULL,
                value_basis TEXT NOT NULL,
                transformation_kind TEXT NOT NULL,
                data_origin TEXT NOT NULL,
                denominator_value_text TEXT,
                time_window_start TEXT,
                time_window_end TEXT,
                source_refs_json TEXT NOT NULL,
                evidence_refs_json TEXT NOT NULL,
                producing_run_id TEXT,
                method TEXT,
                assumptions_json TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (metric_definition_id) REFERENCES metric_definitions(stable_id),
                FOREIGN KEY (knowledge_record_id) REFERENCES knowledge_records(stable_id)
            );
            CREATE INDEX IF NOT EXISTS measurement_observations_knowledge_record
            ON measurement_observations(knowledge_record_id);
            CREATE TABLE IF NOT EXISTS measurement_comparisons (
                stable_id TEXT PRIMARY KEY,
                baseline_observation_id TEXT NOT NULL,
                comparison_observation_id TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (baseline_observation_id) REFERENCES measurement_observations(stable_id),
                FOREIGN KEY (comparison_observation_id) REFERENCES measurement_observations(stable_id)
            );
            CREATE TABLE IF NOT EXISTS measurement_transformations (
                output_observation_id TEXT PRIMARY KEY,
                operation TEXT NOT NULL,
                formula TEXT NOT NULL,
                method TEXT NOT NULL,
                method_version TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                FOREIGN KEY (output_observation_id) REFERENCES measurement_observations(stable_id)
            );
            CREATE TABLE IF NOT EXISTS measurement_transformation_inputs (
                output_observation_id TEXT NOT NULL,
                input_observation_id TEXT NOT NULL,
                input_role TEXT NOT NULL,
                input_order INTEGER NOT NULL,
                PRIMARY KEY (output_observation_id, input_observation_id),
                UNIQUE (output_observation_id, input_role, input_order),
                FOREIGN KEY (output_observation_id) REFERENCES measurement_transformations(output_observation_id),
                FOREIGN KEY (input_observation_id) REFERENCES measurement_observations(stable_id)
            );
            