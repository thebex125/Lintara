-- ============================================================================
-- TrafficMind AI — Production PostgreSQL + PostGIS Database Schema
-- Architecture: GPS + CCTV Public + YOLO11 + ByteTrack + Random Forest + Routing
-- ============================================================================

-- 1. Enable Spatial & UUID Extensions
CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ----------------------------------------------------------------------------
-- TABEL 1: cameras
-- Informasi CCTV, koordinat GPS, URL siaran langsung & status kamera
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS cameras (
    id SERIAL PRIMARY KEY,
    camera_id VARCHAR(64) UNIQUE NOT NULL,             -- e.g. 'CAM-JKP-POLDA-01'
    camera_name VARCHAR(150) NOT NULL,                 -- e.g. 'CCTV JKP POLDA JPO JL. GATOT SUBROTO 7'
    agency VARCHAR(150) NOT NULL,                      -- e.g. 'PEMPROV DKI JAKARTA (POLDA METRO JAYA)'
    city VARCHAR(100) NOT NULL,
    region VARCHAR(100) NOT NULL,
    stream_url TEXT NOT NULL,                          -- Direct HLS / RTSP / embed URL
    stream_type VARCHAR(32) NOT NULL DEFAULT 'hls',    -- 'hls', 'rtsp', 'embed', 'snapshot'
    road_segment_id VARCHAR(64),                       -- FK referensi ruas jalan
    status VARCHAR(20) NOT NULL DEFAULT 'online',      -- 'online', 'offline', 'maintenance'
    geom GEOMETRY(Point, 4326) NOT NULL,               -- WGS84 Spatial Point (Longitude, Latitude)
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_cameras_geom ON cameras USING GIST(geom);
CREATE INDEX IF NOT EXISTS idx_cameras_status ON cameras(status);

-- ----------------------------------------------------------------------------
-- TABEL 2: road_segments
-- Data geometris ruas jalan dari OpenStreetMap (OSM) sebagai graf routing
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS road_segments (
    id SERIAL PRIMARY KEY,
    road_segment_id VARCHAR(64) UNIQUE NOT NULL,       -- e.g. 'ROAD-JKT-GATSU-01'
    name VARCHAR(150) NOT NULL,                        -- e.g. 'Jl. Jenderal Gatot Subroto'
    osm_way_id BIGINT,
    highway_type VARCHAR(32) NOT NULL DEFAULT 'primary', -- 'motorway', 'primary', 'secondary'
    length_meters NUMERIC(10, 2) NOT NULL,
    max_speed_kmh NUMERIC(5, 2) NOT NULL DEFAULT 50.0,
    has_cctv BOOLEAN NOT NULL DEFAULT FALSE,
    geom GEOMETRY(LineString, 4326) NOT NULL,          -- WGS84 LineString ruas jalan
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_road_segments_geom ON road_segments USING GIST(geom);
CREATE INDEX IF NOT EXISTS idx_road_segments_osm ON road_segments(osm_way_id);

-- ----------------------------------------------------------------------------
-- TABEL 3: camera_road_mapping
-- Relasi spasial antara titik kamera CCTV dengan ruas jalan terkait
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS camera_road_mapping (
    id SERIAL PRIMARY KEY,
    camera_id VARCHAR(64) NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE,
    road_segment_id VARCHAR(64) NOT NULL REFERENCES road_segments(road_segment_id) ON DELETE CASCADE,
    direction VARCHAR(32) DEFAULT 'two-way',           -- 'northbound', 'southbound', 'two-way'
    distance_to_road_meters NUMERIC(7, 2),
    is_primary_sensor BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_camera_road UNIQUE (camera_id, road_segment_id)
);

CREATE INDEX IF NOT EXISTS idx_cam_road_map ON camera_road_mapping(camera_id, road_segment_id);

-- ----------------------------------------------------------------------------
-- TABEL 4: traffic_measurements
-- Hasil deteksi kendaraan (YOLO11) dan pelacakan (ByteTrack) per interval
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS traffic_measurements (
    id BIGSERIAL PRIMARY KEY,
    camera_id VARCHAR(64) NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE,
    recorded_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    car_count INTEGER NOT NULL DEFAULT 0,
    motorcycle_count INTEGER NOT NULL DEFAULT 0,
    bus_count INTEGER NOT NULL DEFAULT 0,
    truck_count INTEGER NOT NULL DEFAULT 0,
    total_vehicles INTEGER GENERATED ALWAYS AS (car_count + motorcycle_count + bus_count + truck_count) STORED,
    road_occupancy NUMERIC(5, 2) NOT NULL DEFAULT 0.0, -- Persentase okupansi jalan (0-100%)
    vehicle_flow INTEGER NOT NULL DEFAULT 0,           -- Kendaraan yang melewati garis virtual per menit
    queue_length_meters NUMERIC(7, 2) NOT NULL DEFAULT 0.0, -- Panjang antrean terdeteksi
    estimated_speed_kmh NUMERIC(5, 2) NOT NULL DEFAULT 35.0 -- Kecepatan estimasi ByteTrack
);

CREATE INDEX IF NOT EXISTS idx_traffic_meas_cam_time ON traffic_measurements(camera_id, recorded_at DESC);

-- ----------------------------------------------------------------------------
-- TABEL 5: traffic_conditions
-- Klasifikasi tingkat kemacetan berbasis aturan (Rule-Based Classification)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS traffic_conditions (
    id BIGSERIAL PRIMARY KEY,
    camera_id VARCHAR(64) NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE,
    road_segment_id VARCHAR(64) REFERENCES road_segments(road_segment_id) ON DELETE SET NULL,
    classified_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    congestion_level SMALLINT NOT NULL,                -- 0: Lancar, 1: Ramai, 2: Padat, 3: Macet
    congestion_label VARCHAR(32) NOT NULL,             -- 'Lancar', 'Ramai', 'Padat', 'Macet'
    congestion_score NUMERIC(5, 2) NOT NULL,           -- Skor komposit kemacetan (0-100)
    primary_cause VARCHAR(100)                         -- e.g. 'Volume Tinggi', 'Antrean Panjang'
);

CREATE INDEX IF NOT EXISTS idx_traffic_cond_road ON traffic_conditions(road_segment_id, classified_at DESC);

-- ----------------------------------------------------------------------------
-- TABEL 6: traffic_predictions
-- Hasil inferensi Machine Learning Random Forest (Prediksi t+5, t+10, t+15 menit)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS traffic_predictions (
    id BIGSERIAL PRIMARY KEY,
    camera_id VARCHAR(64) NOT NULL REFERENCES cameras(camera_id) ON DELETE CASCADE,
    road_segment_id VARCHAR(64) REFERENCES road_segments(road_segment_id) ON DELETE SET NULL,
    predicted_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    time_horizon_min INTEGER NOT NULL DEFAULT 15,      -- 5, 10, atau 15 menit ke depan
    model_version VARCHAR(64) NOT NULL DEFAULT 'RandomForestClassifier_v2',
    predicted_level SMALLINT NOT NULL,                 -- 0: Lancar, 1: Ramai, 2: Padat, 3: Macet
    predicted_label VARCHAR(32) NOT NULL,
    risk_percentage NUMERIC(5, 2) NOT NULL,            -- Probabilitas / Voting pohon keputusan (0-100%)
    predicted_speed_kmh NUMERIC(5, 2) NOT NULL,
    risk_status VARCHAR(32) NOT NULL                   -- 'Aman', 'Waspada', 'Bahaya'
);

CREATE INDEX IF NOT EXISTS idx_traffic_pred_cam ON traffic_predictions(camera_id, predicted_at DESC);

-- ----------------------------------------------------------------------------
-- TABEL 7: route_requests
-- Riwayat permintaan navigasi pengguna (berdasarkan GPS & tujuan)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS route_requests (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_session_id VARCHAR(64),
    origin_name VARCHAR(150),
    origin_geom GEOMETRY(Point, 4326) NOT NULL,         -- Titik awal dari GPS perangkat
    destination_name VARCHAR(150),
    destination_geom GEOMETRY(Point, 4326) NOT NULL,    -- Titik tujuan
    requested_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_route_req_time ON route_requests(requested_at DESC);

-- ----------------------------------------------------------------------------
-- TABEL 8: route_alternatives
-- Alternatif rute yang dihasilkan routing engine (Dijkstra/A* dengan bobot AI)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS route_alternatives (
    id BIGSERIAL PRIMARY KEY,
    request_id UUID NOT NULL REFERENCES route_requests(id) ON DELETE CASCADE,
    route_index SMALLINT NOT NULL DEFAULT 0,           -- 0: Rute Utama, 1: Alternatif 1, 2: Alternatif 2
    route_name VARCHAR(150) NOT NULL,
    distance_meters NUMERIC(10, 2) NOT NULL,
    estimated_duration_sec INTEGER NOT NULL,
    congestion_risk VARCHAR(32) NOT NULL,              -- 'Rendah', 'Sedang', 'Tinggi'
    cctv_coverage_pct NUMERIC(5, 2) NOT NULL,          -- Persentase rute yang terpantau CCTV
    is_recommended BOOLEAN NOT NULL DEFAULT FALSE,
    geom GEOMETRY(LineString, 4326) NOT NULL           -- Geometri rute lengkap
);

CREATE INDEX IF NOT EXISTS idx_route_alt_req ON route_alternatives(request_id);
