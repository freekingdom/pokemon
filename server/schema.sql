CREATE TABLE schema_migrations (
 version INTEGER PRIMARY KEY,
 database_id TEXT NOT NULL,
 applied_at TEXT NOT NULL,
 source_digest TEXT,
 backup_path TEXT
) STRICT;
CREATE TABLE users (
 id TEXT PRIMARY KEY,
 username TEXT NOT NULL,
 username_key TEXT NOT NULL UNIQUE,
 role TEXT NOT NULL CHECK(role IN ('admin','user')),
 status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected','disabled')),
 password_algorithm TEXT NOT NULL CHECK(password_algorithm='scrypt'),
 password_salt TEXT NOT NULL,
 password_hash TEXT NOT NULL,
 created_at TEXT NOT NULL,
 updated_at TEXT NOT NULL,
 CHECK(role!='admin' OR status!='disabled')
) STRICT;
CREATE TABLE personal_collections (
 user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
 revision INTEGER NOT NULL CHECK(revision>0),
 selected_a TEXT,
 selected_b TEXT
) STRICT;
CREATE TABLE preset_library (
 id INTEGER PRIMARY KEY CHECK(id=1),
 revision INTEGER NOT NULL CHECK(revision>0)
) STRICT;
CREATE TABLE decks (
 row_id INTEGER PRIMARY KEY,
 id TEXT NOT NULL,
 owner_id TEXT REFERENCES personal_collections(user_id) ON DELETE CASCADE,
 name TEXT NOT NULL,
 subtitle TEXT NOT NULL,
 color TEXT NOT NULL,
 metadata_json TEXT NOT NULL CHECK(json_valid(metadata_json)),
 position INTEGER NOT NULL CHECK(position>=0)
) STRICT;
CREATE UNIQUE INDEX personal_deck_id ON decks(owner_id,id) WHERE owner_id IS NOT NULL;
CREATE UNIQUE INDEX preset_deck_id ON decks(id) WHERE owner_id IS NULL;
CREATE INDEX deck_order ON decks(owner_id,position);
CREATE TABLE deck_cards (
 deck_row_id INTEGER NOT NULL REFERENCES decks(row_id) ON DELETE CASCADE,
 card_key TEXT NOT NULL,
 quantity INTEGER NOT NULL CHECK(quantity BETWEEN 1 AND 60),
 position INTEGER NOT NULL CHECK(position>=0),
 PRIMARY KEY(deck_row_id,card_key)
) STRICT;
CREATE TABLE content_updates (
 id TEXT PRIMARY KEY,
 position INTEGER NOT NULL
) STRICT;
