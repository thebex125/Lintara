/**
 * TrafficMind AI — Jakarta & Kota Bekasi, Jawa Barat
 * Frontend: JavaScript + Leaflet Map
 * Backend: Python FastAPI + OpenCV Computer Vision + Scikit-Learn Random Forest
 */

// Global State
let map;
let activeRouteIndex = 0;
let routePolylines = [];
let roadNetworkPolylines = [];
let cameraMarkers = [];
let activeCctvIndex = 24;
let isJamSimulated = false;
let tileLayer;
let currentLayerType = 'google';
let hlsPlayer = null;
let currentRegion = 'ALL';
let currentSearchQuery = '';

// Geolocation (GPS Browser) & Live Navigation State
let userLocation = null; // { lat, lng, accuracy }
let userMarker = null;
let userAccuracyCircle = null;
let watchPositionId = null;
let isLiveTrackingActive = false;
let originMarker = null;
let destMarker = null;
let currentOriginCoords = [-6.1754, 106.8272]; // Default: Monas Jakarta Pusat
let currentOriginName = "Lokasi Anda saat ini (GPS)";
let currentDestinationCoords = null; // Awalnya NULL: belum ada rute/tujuan sebelum dicari!
let currentDestinationName = "";
let isRouteActive = false; // Rute & panel rute baru aktif jika pengguna telah mencari rute
let selectedPlace = null; // Tempat yang dipilih pengguna dari hasil pencarian

// Basis Data Terkurasi POI & Universitas Indonesia (Pencarian Instan Google Maps Style)
const KNOWN_INDONESIAN_POIS = [
  // Universitas Terkemuka
  { name: "Universitas Indonesia (UI) Kampus Depok", category: "Universitas Negeri", icon: "🎓", address: "Jl. Margonda Raya, Pondok Cina, Kota Depok", lat: -6.3603, lng: 106.8272, tags: ["universitas", "ui", "kampus", "depok"] },
  { name: "Universitas Indonesia (UI) Salemba", category: "Universitas Negeri", icon: "🎓", address: "Jl. Salemba Raya No.4, Kenari, Senen, Jakarta Pusat", lat: -6.1951, lng: 106.8504, tags: ["universitas", "ui", "salemba", "fk ui", "kedokteran"] },
  { name: "Universitas Trisakti (Kampus A)", category: "Universitas Swasta", icon: "🎓", address: "Jl. Kyai Tapa No.1, Tomang, Grogol Petamburan, Jakarta Barat", lat: -6.1672, lng: 106.7888, tags: ["universitas", "trisakti", "usakti", "grogol"] },
  { name: "Universitas Tarumanagara (UNTAR)", category: "Universitas Swasta", icon: "🎓", address: "Jl. Letjen S. Parman No.1, Tomang, Grogol, Jakarta Barat", lat: -6.1685, lng: 106.7865, tags: ["universitas", "untar", "tarumanagara", "grogol"] },
  { name: "Universitas Negeri Jakarta (UNJ)", category: "Universitas Negeri", icon: "🎓", address: "Jl. R.M. Mangunjaya, Rawamangun, Pulo Gadung, Jakarta Timur", lat: -6.1948, lng: 106.8782, tags: ["universitas", "unj", "rawamangun", "kampus"] },
  { name: "Universitas Bina Nusantara (BINUS Anggrek)", category: "Universitas Swasta", icon: "🎓", address: "Jl. Kebon Jeruk Raya No.27, Kebon Jeruk, Jakarta Barat", lat: -6.2018, lng: 106.7820, tags: ["universitas", "binus", "bina nusantara", "anggrek"] },
  { name: "Universitas Bina Nusantara (BINUS Syahdan)", category: "Universitas Swasta", icon: "🎓", address: "Jl. K. H. Syahdan No.9, Palmerah, Jakarta Barat", lat: -6.2005, lng: 106.7852, tags: ["universitas", "binus", "syahdan", "palmerah"] },
  { name: "Universitas Katolik Indonesia Atma Jaya", category: "Universitas Swasta", icon: "🎓", address: "Jl. Jenderal Sudirman No.51, Semanggi, Setiabudi, Jakarta Selatan", lat: -6.2188, lng: 106.8153, tags: ["universitas", "atma jaya", "atmajaya", "semanggi"] },
  { name: "Universitas Mercu Buana (UMB)", category: "Universitas Swasta", icon: "🎓", address: "Jl. Meruya Selatan No.1, Kembangan, Jakarta Barat", lat: -6.2081, lng: 106.7388, tags: ["universitas", "mercu buana", "meruya"] },
  { name: "Universitas Pancasila", category: "Universitas Swasta", icon: "🎓", address: "Jl. Srengseng Sawah, Jagakarsa, Jakarta Selatan", lat: -6.3402, lng: 106.8335, tags: ["universitas", "pancasila", "lenteng agung"] },
  { name: "Universitas Gunadarma (Kampus D)", category: "Universitas Swasta", icon: "🎓", address: "Jl. Margonda Raya No.100, Pondok Cina, Depok", lat: -6.3688, lng: 106.8331, tags: ["universitas", "gunadarma", "gundar", "depok"] },
  { name: "Universitas Gunadarma (Kampus J Kalimalang)", category: "Universitas Swasta", icon: "🎓", address: "Jl. KH. Noer Ali, Jakasampurna, Kalimalang, Kota Bekasi", lat: -6.2483, lng: 106.9688, tags: ["universitas", "gunadarma", "kalimalang", "bekasi"] },
  { name: "Institut Pertanian Bogor (IPB Dramaga)", category: "Institut Negeri", icon: "🎓", address: "Jl. Raya Dramaga, Babakan, Dramaga, Bogor", lat: -6.5599, lng: 106.7264, tags: ["universitas", "ipb", "institut pertanian bogor", "bogor"] },
  { name: "Institut Teknologi Bandung (ITB)", category: "Institut Negeri", icon: "🎓", address: "Jl. Ganesa No.10, Lebak Siliwangi, Coblong, Kota Bandung", lat: -6.8915, lng: 107.6107, tags: ["universitas", "itb", "bandung"] },
  { name: "Universitas Gadjah Mada (UGM)", category: "Universitas Negeri", icon: "🎓", address: "Bulaksumur, Caturtunggal, Depok, Sleman, DI Yogyakarta", lat: -7.7713, lng: 110.3775, tags: ["universitas", "ugm", "gadjah mada", "jogja"] },
  { name: "UIN Syarif Hidayatullah Jakarta", category: "Universitas Islam Negeri", icon: "🎓", address: "Jl. Ir H. Juanda No.95, Cemp. Putih, Ciputat Timur, Tangerang Selatan", lat: -6.3069, lng: 106.7558, tags: ["universitas", "uin", "ciputat"] },

  // Mall & Pusat Belanja
  { name: "Grand Indonesia", category: "Pusat Perbelanjaan", icon: "🛍️", address: "Jl. M.H. Thamrin No.1, Menteng, Jakarta Pusat", lat: -6.1950, lng: 106.8217, tags: ["mall", "grand indonesia", "gi", "thamrin"] },
  { name: "Plaza Indonesia", category: "Pusat Perbelanjaan", icon: "🛍️", address: "Jl. M.H. Thamrin Kav. 28-30, Jakarta Pusat", lat: -6.1928, lng: 106.8228, tags: ["mall", "plaza indonesia", "thamrin"] },
  { name: "Central Park Mall", category: "Pusat Perbelanjaan", icon: "🛍️", address: "Jl. Letjen S. Parman Kav. 28, Tanjung Duren, Jakarta Barat", lat: -6.1775, lng: 106.7905, tags: ["mall", "central park", "cp", "grogol"] },
  { name: "Mall of Indonesia (MOI)", category: "Pusat Perbelanjaan", icon: "🛍️", address: "Jl. Boulevard Barat Raya, Kelapa Gading, Jakarta Utara", lat: -6.1513, lng: 106.8912, tags: ["mall", "moi", "mall of indonesia", "kelapa gading"] },
  { name: "Summarecon Mall Bekasi (SMB)", category: "Pusat Perbelanjaan", icon: "🛍️", address: "Jl. Bulevar Ahmad Yani, Marga Mulya, Bekasi Utara", lat: -6.2255, lng: 106.9998, tags: ["mall", "summarecon", "smb", "bekasi"] },
  { name: "Pondok Indah Mall (PIM)", category: "Pusat Perbelanjaan", icon: "🛍️", address: "Jl. Metro Pondok Indah, Kebayoran Lama, Jakarta Selatan", lat: -6.2654, lng: 106.7836, tags: ["mall", "pim", "pondok indah"] },
  { name: "Kota Kasablanka (Kokas)", category: "Pusat Perbelanjaan", icon: "🛍️", address: "Jl. Casablanca Raya Kav. 88, Tebet, Jakarta Selatan", lat: -6.2241, lng: 106.8431, tags: ["mall", "kokas", "kota kasablanka", "tebet"] },
  { name: "Senayan City", category: "Pusat Perbelanjaan", icon: "🛍️", address: "Jl. Asia Afrika Lot 19, Gelora, Tanah Abang, Jakarta Pusat", lat: -6.2272, lng: 106.7972, tags: ["mall", "sency", "senayan city"] },

  // Rumah Sakit
  { name: "RSUPN Dr. Cipto Mangunkusumo (RSCM)", category: "Rumah Sakit Umum Pusat", icon: "🏥", address: "Jl. Diponegoro No.71, Senen, Jakarta Pusat", lat: -6.1969, lng: 106.8475, tags: ["rumah sakit", "rscm", "cipto mangunkusumo", "salemba"] },
  { name: "RS Siloam Semanggi (MRCCC)", category: "Rumah Sakit Kanker", icon: "🏥", address: "Jl. Garnisun 1 No.2-3, Semanggi, Jakarta Selatan", lat: -6.2198, lng: 106.8175, tags: ["rumah sakit", "siloam", "mrccc", "semanggi"] },
  { name: "RS Jantung Harapan Kita", category: "Rumah Sakit Khusus", icon: "🏥", address: "Jl. Letjen S. Parman Kav. 87, Slipi, Jakarta Barat", lat: -6.1856, lng: 106.7981, tags: ["rumah sakit", "harapan kita", "slipi"] },
  { name: "RS Fatmawati", category: "Rumah Sakit Umum", icon: "🏥", address: "Jl. RS. Fatmawati Raya, Cilandak, Jakarta Selatan", lat: -6.2952, lng: 106.7937, tags: ["rumah sakit", "fatmawati", "cilandak"] },
  { name: "RS Mitra Keluarga Bekasi Barat", category: "Rumah Sakit Swasta", icon: "🏥", address: "Jl. Jend. Ahmad Yani No.1, Kayuringin Jaya, Bekasi Selatan", lat: -6.2415, lng: 106.9928, tags: ["rumah sakit", "mitra keluarga", "bekasi"] },

  // Landmark & Transportasi
  { name: "Monumen Nasional (Monas)", category: "Landmark & Wisata", icon: "📍", address: "Gambir, Kecamatan Gambir, Jakarta Pusat", lat: -6.1754, lng: 106.8272, tags: ["monas", "monumen nasional", "gambir", "wisata"] },
  { name: "Gelora Bung Karno (GBK)", category: "Stadion & Kompleks Olahraga", icon: "🏟️", address: "Jl. Pintu Satu Senayan, Gelora, Jakarta Pusat", lat: -6.2185, lng: 106.8026, tags: ["gbk", "gelora bung karno", "senayan", "stadion"] },
  { name: "Bandara Internasional Soekarno-Hatta (CGK)", category: "Bandara Internasional", icon: "✈️", address: "Pajang, Benda, Kota Tangerang, Banten", lat: -6.1275, lng: 106.6537, tags: ["bandara", "soekarno hatta", "cgk", "airport", "cengkareng"] },
  { name: "Bandara Halim Perdanakusuma (HLP)", category: "Bandara Domestik", icon: "✈️", address: "Jl. Halim Perdana Kusumah, Makasar, Jakarta Timur", lat: -6.2666, lng: 106.8911, tags: ["bandara", "halim", "hlp", "airport"] },
  { name: "Stasiun Gambir", category: "Stasiun Kereta Api", icon: "🚆", address: "Jl. Medan Merdeka Timur No.1, Gambir, Jakarta Pusat", lat: -6.1767, lng: 106.8306, tags: ["stasiun", "gambir", "kereta"] },

  // SPBU
  { name: "SPBU Pertamina Kuningan HR Rasuna Said", category: "Stasiun SPBU", icon: "⛽", address: "Jl. H.R. Rasuna Said, Karet Kuningan, Jakarta Selatan", lat: -6.2230, lng: 106.8320, tags: ["spbu", "pertamina", "bensin", "kuningan"] },
  { name: "SPBU Pertamina Gatot Subroto", category: "Stasiun SPBU", icon: "⛽", address: "Jl. Jenderal Gatot Subroto, Menteng Dalam, Jakarta Selatan", lat: -6.2375, lng: 106.8360, tags: ["spbu", "pertamina", "gatot subroto"] }
];

// Helper Hitung Jarak Garis Lurus & Estimasi Waktu Tempuh Lalu Lintas (Google Maps Style)
function calculateHaversineDistance(lat1, lon1, lat2, lon2) {
  const R = 6371; // radius bumi dalam km
  const dLat = (lat2 - lat1) * Math.PI / 180;
  const dLon = (lon2 - lon1) * Math.PI / 180;
  const a = Math.sin(dLat/2) * Math.sin(dLat/2) +
            Math.cos(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180) *
            Math.sin(dLon/2) * Math.sin(dLon/2);
  const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1-a));
  return R * c;
}

function getEstimatedDistanceAndTime(destLat, destLng) {
  const origin = (userLocation && userLocation.lat) ? [userLocation.lat, userLocation.lng] : currentOriginCoords;
  if (!origin || !origin[0]) return { distStr: '-- km', timeStr: '-- mnt', distKm: 0, timeMin: 0 };
  const dKm = calculateHaversineDistance(origin[0], origin[1], destLat, destLng) * 1.32; // faktor belokan jalan raya
  const distStr = dKm < 1 ? `${Math.round(dKm * 1000)} m` : `${dKm.toFixed(1)} km`;
  const timeMin = Math.max(3, Math.round(dKm * 2.2)); // asumsi ~27 km/jam rata-rata lalu lintas kota
  const timeStr = `${timeMin} mnt`;
  return { distStr, timeStr, distKm: dKm, timeMin };
}

// CCTV Cameras Data synchronized dynamically from FastAPI /api/v1/cctv (733 Titik DKI Jakarta & Kota Bekasi)
let CCTV_CAMERAS = [];

// Map Integration (Google Maps Roadmap Super Ringan, Satelit Hybrid, Medan Terrain, & Dark Navigation)
const MAPBOX_ACCESS_TOKEN = window.MAPBOX_ACCESS_TOKEN || '';

const MAP_STYLES = {
  google: {
    id: 'google',
    name: 'Google Maps Standar',
    url: 'https://{s}.google.com/vt/lyrs=m&x={x}&y={y}&z={z}',
    options: {
      maxZoom: 20,
      subdomains: ['mt0', 'mt1', 'mt2', 'mt3'],
      attribution: '© Google Maps'
    }
  },
  satellite: {
    id: 'satellite',
    name: 'Google Satelit Hybrid',
    url: 'https://{s}.google.com/vt/lyrs=y&x={x}&y={y}&z={z}',
    options: {
      maxZoom: 20,
      subdomains: ['mt0', 'mt1', 'mt2', 'mt3'],
      attribution: '© Google Maps'
    }
  },
  terrain: {
    id: 'terrain',
    name: 'Google Medan (Terrain)',
    url: 'https://{s}.google.com/vt/lyrs=p&x={x}&y={y}&z={z}',
    options: {
      maxZoom: 20,
      subdomains: ['mt0', 'mt1', 'mt2', 'mt3'],
      attribution: '© Google Maps'
    }
  },
  dark: {
    id: 'dark',
    name: 'Mode Gelap (Night)',
    url: MAPBOX_ACCESS_TOKEN
      ? `https://api.mapbox.com/styles/v1/mapbox/navigation-night-v1/tiles/512/{z}/{x}/{y}@2x?access_token=${MAPBOX_ACCESS_TOKEN}`
      : 'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
    options: MAPBOX_ACCESS_TOKEN
      ? {
          tileSize: 512,
          zoomOffset: -1,
          maxZoom: 22,
          attribution: '© Mapbox © OpenStreetMap'
        }
      : {
          maxZoom: 20,
          subdomains: 'abcd',
          attribution: '© OpenStreetMap © CARTO'
        }
  }
};

const MAPBOX_STYLES = {
  satellite: MAP_STYLES.satellite.url,
  dark: MAP_STYLES.dark.url,
  streets: MAP_STYLES.google.url
};

let isCctvVisible = true;
let isGpsVisible = true;

// UI & Selector Lapisan Peta
window.selectMapLayer = function(type) {
  setMapLayer(type);
};

window.toggleMapLayersPanel = function(forceState) {
  const panel = document.getElementById('mapLayersPanel');
  if (!panel) return;
  if (typeof forceState === 'boolean') {
    if (forceState) panel.classList.remove('hidden');
    else panel.classList.add('hidden');
  } else {
    panel.classList.toggle('hidden');
  }
};

window.toggleCctvMarkersVisibility = function(show) {
  isCctvVisible = show;
  if (!show) {
    cameraMarkers.forEach(m => map.removeLayer(m));
    cameraMarkers = [];
    showNotification("CCTV Disembunyikan", "Pin kamera dinonaktifkan dari tampilan peta.");
  } else {
    renderCameraMarkers();
    showNotification("CCTV Ditampilkan", "1.400+ kamera CCTV live kembali aktif di peta.");
  }
};

window.toggleGpsMarkerVisibility = function(show) {
  isGpsVisible = show;
  if (!show) {
    if (userMarker) map.removeLayer(userMarker);
    if (userAccuracyCircle) map.removeLayer(userAccuracyCircle);
    if (originMarker) map.removeLayer(originMarker);
    showNotification("Lokasi Disembunyikan", "Pin lokasi GPS Anda disembunyikan.");
  } else {
    renderUserGpsMarker(currentOriginCoords[0], currentOriginCoords[1], (userLocation && userLocation.accuracy) || 80);
    showNotification("Lokasi Ditampilkan", "Pin lokasi GPS Anda kembali aktif di peta.");
  }
};

function updateLayerSelectorUI() {
  const cards = ['google', 'satellite', 'terrain', 'dark'];
  cards.forEach(k => {
    const el = document.getElementById(`layerCard_${k}`);
    if (el) {
      if (k === currentLayerType) {
        el.className = 'layer-card p-2.5 rounded-2xl border transition text-left flex flex-col justify-between group relative overflow-hidden bg-surface-800/90 border-indigo-500 ring-2 ring-indigo-500/30';
      } else {
        el.className = 'layer-card p-2.5 rounded-2xl border transition text-left flex flex-col justify-between group relative overflow-hidden bg-surface-850 border-surface-700/80 hover:border-surface-600';
      }
    }
  });
}

// Regional Map View Coordinates for Smooth Flying
const REGION_CENTERS = {
  'ALL': { center: [-6.9000, 109.5000], zoom: 7 },
  'Kota Bekasi': { center: [-6.2420, 107.0020], zoom: 13 },
  'Jakarta Pusat': { center: [-6.1800, 106.8300], zoom: 13 },
  'Jakarta Selatan': { center: [-6.2600, 106.8100], zoom: 13 },
  'Jakarta Timur': { center: [-6.2200, 106.8800], zoom: 13 },
  'Jakarta Barat': { center: [-6.1700, 106.7700], zoom: 13 },
  'Jakarta Utara': { center: [-6.1400, 106.8900], zoom: 13 },
  'Bogor & Puncak': { center: [-6.6600, 106.9100], zoom: 12 },
  'Jawa Barat': { center: [-6.9100, 107.6100], zoom: 12 },
  'Jawa Tengah & DIY': { center: [-7.4000, 110.5000], zoom: 10 },
  'D.I. Yogyakarta & Jateng': { center: [-7.7956, 110.3695], zoom: 11 },
  'Jawa Timur': { center: [-7.3200, 112.7300], zoom: 11 },
  'Bali & Nusa Tenggara': { center: [-8.5000, 115.0000], zoom: 9 },
  'Sumatera': { center: [-1.5000, 103.5000], zoom: 7 },
  'Kalimantan & Sulawesi': { center: [-2.5000, 118.0000], zoom: 6 },
  'Banten & Tangerang': { center: [-6.2500, 106.5200], zoom: 12 },
  'Jalan Tol Nasional': { center: [-6.3500, 107.1500], zoom: 9 }
};

// Filter Region & Search Handler Functions
function filterRegion(reg) {
  currentRegion = reg;
  updateCctvDropdown();
  renderCameraMarkers();

  if (map && REGION_CENTERS[reg]) {
    map.flyTo(REGION_CENTERS[reg].center, REGION_CENTERS[reg].zoom, { duration: 1.2 });
  }
}

function searchCctv(q) {
  currentSearchQuery = (q || '').toLowerCase().trim();
  updateCctvDropdown();
  renderCameraMarkers();
}

function updateCctvDropdown() {
  const select = document.getElementById('cctvSelector');
  if (!select) return;

  const filtered = CCTV_CAMERAS.filter(c => {
    const matchReg = currentRegion === 'ALL' || c.region === currentRegion;
    const matchSearch = !currentSearchQuery || 
      c.name.toLowerCase().includes(currentSearchQuery) || 
      c.code.toLowerCase().includes(currentSearchQuery) || 
      c.agency.toLowerCase().includes(currentSearchQuery);
    return matchReg && matchSearch;
  });

  if (filtered.length === 0) {
    select.innerHTML = '<option value="-1">Tidak ada kamera ditemukan</option>';
    return;
  }

  // Group by Region, prioritizing cameras with real HLS streams
  const groups = {};
  filtered.forEach(c => {
    const reg = c.region || 'Lainnya';
    if (!groups[reg]) groups[reg] = [];
    groups[reg].push(c);
  });

  let html = '';
  for (const [reg, cams] of Object.entries(groups)) {
    // Sort so live HLS cameras appear at the top of each region
    cams.sort((a, b) => {
      const aLive = a.live_stream && a.live_stream.includes('.m3u8') ? 1 : 0;
      const bLive = b.live_stream && b.live_stream.includes('.m3u8') ? 1 : 0;
      return bLive - aLive;
    });

    html += `<optgroup label="${reg} (${cams.length})">`;
    cams.forEach(c => {
      const isSel = c.id === activeCctvIndex ? 'selected' : '';
      const isLive = c.live_stream && c.live_stream.includes('.m3u8');
      const badge = isLive ? '🔴 [LIVE HD] ' : '';
      html += `<option value="${c.id}" ${isSel}>${badge}${c.name}</option>`;
    });
    html += '</optgroup>';
  }
  select.innerHTML = html;
  if (CCTV_CAMERAS.some(c => c.id === activeCctvIndex)) {
    select.value = activeCctvIndex;
  }
}

// 3 Major Route Alternatives (Jakarta -> Summarecon Mall Bekasi)
const ROUTE_DATA = [
  {
    index: 0,
    name: "Rute Utama (Tol Becakayu)",
    recommended: true,
    distance: "12.5 km",
    time: "28 min",
    condition: "Lancar",
    conditionColor: "green",
    risk: "Rendah (≈ 15%)",
    riskBadge: "Aman",
    hasCctvCoverage: true,
    coverageDesc: "100% Terpantau CCTV Resmi Kota Bekasi",
    recommendationTitle: "Rute utama masih aman digunakan.",
    recommendationDesc: "Jalur bebas hambatan tercepat via Tol Becakayu keluar Gerbang Marga Jaya langsung menuju Summarecon Mall Bekasi.",
    coords: [
      [-6.2425, 106.8720], // Cawang / Jakarta
      [-6.2440, 106.8950],
      [-6.2480, 106.9200],
      [-6.2510, 106.9530], // Kalimalang Caman
      [-6.2470, 106.9750], // Marga Jaya / Becakayu Exit
      [-6.2420, 106.9940], // Simpang BCP / Pemkot
      [-6.2335, 106.9980], // Flyover Summarecon
      [-6.2255, 106.9998]  // Summarecon Mall Bekasi
    ]
  },
  {
    index: 1,
    name: "Rute Alternatif 1 (Jl. Raya Kalimalang)",
    recommended: false,
    distance: "14.1 km",
    time: "32 min",
    condition: "Ramai",
    conditionColor: "amber",
    risk: "Sedang (≈ 32%)",
    riskBadge: "Waspada",
    hasCctvCoverage: true,
    coverageDesc: "Terpantau CCTV Sebagian (Caman & BCP)",
    recommendationTitle: "Alternatif non-tol melalui arteri Kalimalang.",
    recommendationDesc: "Pantau antrean di Perempatan Caman dan Simpang BCP sebelum beralih ke jalan arteri ini.",
    coords: [
      [-6.2425, 106.8720],
      [-6.2460, 106.8850],
      [-6.2490, 106.9150],
      [-6.2515, 106.9535], // Caman
      [-6.2500, 106.9720], // Galaxy
      [-6.2450, 106.9910], // BCP
      [-6.2335, 106.9980],
      [-6.2255, 106.9998]
    ]
  },
  {
    index: 2,
    name: "Rute Alternatif 2 (Jl. I Gusti Ngurah Rai / Kranji)",
    recommended: false,
    distance: "15.7 km",
    time: "35 min",
    condition: "Macet",
    conditionColor: "red",
    risk: "Tinggi (≈ 65%)",
    riskBadge: "Padat",
    hasCctvCoverage: true,
    coverageDesc: "Terpantau CCTV Stasiun Kota Bekasi & Cevest",
    recommendationTitle: "Kepadatan tinggi di perlintasan stasiun.",
    recommendationDesc: "Terjadi antrean kendaraan di sekitar Stasiun Kranji dan Jl. Ir. H. Juanda Stasiun Kota Bekasi.",
    coords: [
      [-6.2425, 106.8720],
      [-6.2280, 106.8920],
      [-6.2190, 106.9250],
      [-6.2180, 106.9550], // Ngurah Rai
      [-6.2260, 106.9780], // Cevest Kranji
      [-6.2365, 107.0015], // Stasiun Bekasi
      [-6.2255, 106.9998]  // Summarecon Mall Bekasi
    ]
  }
];

// Background Road Network in Bekasi & Jakarta (4 Tingkat Kondisi: Hijau, Kuning, Oranye, Merah)
const BACKGROUND_ROADS = [
  // 1. HIJAU: LANCAR (Bebas Hambatan Tol & Jalur Cepat)
  { name: "Tol Becakayu", coords: [[-6.2425, 106.8720], [-6.2440, 106.8950], [-6.2480, 106.9200], [-6.2510, 106.9530], [-6.2470, 106.9750]], color: '#10b981', weight: 5, status: 'Lancar', hasCctv: true },
  { name: "Tol Japek Elevated (MBZ)", coords: [[-6.2425, 106.8720], [-6.2550, 106.9050], [-6.2620, 106.9500], [-6.2650, 106.9950]], color: '#10b981', weight: 5, status: 'Lancar', hasCctv: true },
  { name: "Jl. Jend. Ahmad Yani Utara", coords: [[-6.2335, 106.9980], [-6.2255, 106.9998], [-6.2100, 107.0050]], color: '#10b981', weight: 4, status: 'Lancar', hasCctv: true },

  // 2. KUNING: RAMAI (Arteri Primer Kalimalang & Cut Mutia)
  { name: "Jl. Raya Kalimalang (KH. Noer Ali)", coords: [[-6.2425, 106.8720], [-6.2490, 106.9050], [-6.2530, 106.9380], [-6.2500, 106.9720]], color: '#eab308', weight: 4.5, status: 'Ramai', hasCctv: true },
  { name: "Jl. Cut Mutia / Rawa Semut", coords: [[-6.2580, 106.9920], [-6.2650, 107.0100], [-6.2700, 107.0250]], color: '#eab308', weight: 4, status: 'Ramai', hasCctv: true },

  // 3. ORANYE: PADAT (Kawasan Industri & Simpang Pusat Kota)
  { name: "Jl. Raya Siliwangi / Narogong", coords: [[-6.2420, 106.9940], [-6.2580, 106.9920], [-6.2800, 106.9850]], color: '#f97316', weight: 4.5, status: 'Padat', hasCctv: true },
  { name: "Simpang BCP / Marga Jaya", coords: [[-6.2470, 106.9750], [-6.2420, 106.9940]], color: '#f97316', weight: 5, status: 'Padat', hasCctv: true },

  // 4. MERAH: MACET (Perlintasan Padat Stasiun & Arteri Juanda)
  { name: "Jl. Ir. H. Juanda (Stasiun Bekasi - Terminal)", coords: [[-6.2365, 107.0015], [-6.2450, 107.0250], [-6.2550, 107.0500]], color: '#ef4444', weight: 5, status: 'Macet', hasCctv: true },
  { name: "Arteri Ngurah Rai / Stasiun Kranji", coords: [[-6.2180, 106.9550], [-6.2260, 106.9780], [-6.2365, 107.0015]], color: '#ef4444', weight: 4.5, status: 'Macet', hasCctv: true }
];

// Initialize Application
window.addEventListener('DOMContentLoaded', () => {
  if (window.lucide) {
    try { lucide.createIcons(); } catch (e) { console.warn("Lucide error:", e); }
  }

  try { initMap(); } catch (e) { console.error("Map init error:", e); }
  try { fetchCctvFromApi(true); } catch (e) { console.error("CCTV fetch error:", e); }
  try { initGeolocation(); } catch (e) { console.warn("Geolocation init error:", e); }
  try { setupEventListeners(); } catch (e) { console.error("Event listeners error:", e); }
  try { initSparklineCharts(); } catch (e) { console.warn("Charts error:", e); }
  try { startLiveClock(); } catch (e) { console.warn("Clock error:", e); }
  try { initDraggableQuickCard(); } catch (e) { console.warn("Card error:", e); }

  setInterval(() => {
    if (!document.hidden) fetchCctvFromApi(false);
  }, 90000);
});

// Fetch CCTV and AI detection data from backend endpoint /api/v1/cctv (Hanya Kamera Online)
async function fetchCctvFromApi(initialLoad = false) {
  try {
    const response = await fetch('/api/v1/cctv?online_only=true');
    if (!response.ok) return;
    const json = await response.json();
    if (json.status === 'success' && Array.isArray(json.data)) {
      const incomingIds = json.data.map(c => c.id).join(',');
      const currentIds = CCTV_CAMERAS.map(c => c.id).join(',');

      // Deteksi dinamis: jika ada kamera baru online atau ada kamera yang mati
      if (incomingIds !== currentIds || CCTV_CAMERAS.length === 0) {
        CCTV_CAMERAS = json.data.map(apiCam => ({
          id: apiCam.id,
          name: apiCam.name,
          code: `${apiCam.cctv_id} #${apiCam.road_segment_id}`,
          agency: apiCam.agency,
          region: apiCam.region || 'DKI Jakarta',
          stream_url: apiCam.stream_url,
          live_stream: apiCam.live_stream || '',
          coords: [apiCam.latitude, apiCam.longitude],
          mobil: apiCam.vehicles.mobil,
          motor: apiCam.vehicles.motor,
          bus: apiCam.vehicles.bus,
          truk: apiCam.vehicles.truk,
          avgSpeed: apiCam.average_speed_kmh,
          density: apiCam.congestion_status,
          densityColor: apiCam.density_level === 'kritis' || apiCam.density_level === 'tinggi' ? 'red' : (apiCam.density_level === 'sedang' ? 'orange' : 'green'),
          status: 'Online',
          isActualCctv: true
        }));

        // Pastikan activeCctvIndex valid di daftar kamera online
        if (!CCTV_CAMERAS.some(c => c.id === activeCctvIndex) && CCTV_CAMERAS.length > 0) {
          activeCctvIndex = CCTV_CAMERAS[0].id;
        }

        updateCctvDropdown();
        renderCameraMarkers();
        const badge = document.getElementById('cctvCountBadge');
        if (badge) badge.innerText = `${CCTV_CAMERAS.length} Kamera Online`;
      }

      // Pembaruan data analitik kendaraan
      json.data.forEach(apiCam => {
        const target = CCTV_CAMERAS.find(c => c.id === apiCam.id);
        if (target) {
          target.mobil = apiCam.vehicles.mobil;
          target.motor = apiCam.vehicles.motor;
          target.bus = apiCam.vehicles.bus;
          target.truk = apiCam.vehicles.truk;
          target.avgSpeed = apiCam.average_speed_kmh;
          target.density = apiCam.congestion_status;
          target.stream_url = apiCam.stream_url;
          target.densityColor = apiCam.density_level === 'kritis' || apiCam.density_level === 'tinggi' ? 'red' : (apiCam.density_level === 'sedang' ? 'orange' : 'green');
        }
      });

      const currentCam = CCTV_CAMERAS.find(c => c.id === activeCctvIndex) || CCTV_CAMERAS[0];
      if (currentCam) {
        const countMobil = document.getElementById('countMobil');
        if (countMobil) countMobil.innerText = currentCam.mobil.toLocaleString('id-ID');
        const countMotor = document.getElementById('countMotor');
        if (countMotor) countMotor.innerText = currentCam.motor.toLocaleString('id-ID');
        const countBus = document.getElementById('countBus');
        if (countBus) countBus.innerText = currentCam.bus.toLocaleString('id-ID');
        const countTruk = document.getElementById('countTruk');
        if (countTruk) countTruk.innerText = currentCam.truk.toLocaleString('id-ID');
        const avgSpeed = document.getElementById('avgSpeed');
        if (avgSpeed) avgSpeed.innerText = `${currentCam.avgSpeed} km/jam`;
        const statusEl = document.getElementById('cctvDensityStatus');
        if (statusEl && currentCam.density) {
          statusEl.innerText = currentCam.density;
          if (currentCam.density === 'Lancar') {
            statusEl.className = 'font-extrabold text-emerald-400 font-mono';
          } else if (currentCam.density.includes('Ramai')) {
            statusEl.className = 'font-extrabold text-amber-400 font-mono';
          } else {
            statusEl.className = 'font-extrabold text-rose-400 font-mono';
          }
        }
        const disp = document.getElementById('apiStreamUrlDisplay');
        if (disp) disp.innerText = currentCam.stream_url;

        if (initialLoad) {
          // Map-First: Saat pertama dibuka, set data tanpa memulai video live
          changeCCTV(currentCam.id, false);
        }
      }
    }
  } catch (err) {
    console.debug('API /api/v1/cctv fallback:', err);
  }
}

// Play whatever stream_url is given by FastAPI /api/v1/cctv
function playStreamFromApi(streamUrl) {
  const streamImg = document.getElementById('cctvStreamImg');
  const fsStreamImg = document.getElementById('fsCctvStreamImg');
  const videoEl = document.getElementById('cctvVideo');
  const iframeEl = document.getElementById('cctvIframe');
  const displayBadge = document.getElementById('apiStreamUrlDisplay');
  if (displayBadge) displayBadge.innerText = streamUrl;

  // Helper: hide all players
  const hideAll = () => {
    if (streamImg) streamImg.classList.add('hidden');
    if (videoEl) { videoEl.classList.add('hidden'); videoEl.src = ''; }
    if (iframeEl) { iframeEl.classList.add('hidden'); iframeEl.src = 'about:blank'; }
    if (hlsPlayer) { hlsPlayer.destroy(); hlsPlayer = null; }
  };

  // 1. MJPEG backend stream
  if (streamUrl.includes('/api/v1/cctv') && streamUrl.includes('/stream')) {
    hideAll();
    if (streamImg) {
      streamImg.classList.remove('hidden');
      streamImg.src = streamUrl;
    }
    if (fsStreamImg) fsStreamImg.src = streamUrl;
    return;
  }

  // 2. HLS .m3u8 stream — played directly in browser via hls.js
  if (streamUrl.includes('.m3u8')) {
    hideAll();
    if (videoEl) {
      videoEl.classList.remove('hidden');
      if (window.Hls && Hls.isSupported()) {
        hlsPlayer = new Hls({
          enableWorker: true,
          manifestLoadingTimeOut: 8000,
          manifestLoadingMaxRetry: 1,
          levelLoadingTimeOut: 8000
        });
        hlsPlayer.loadSource(streamUrl);
        hlsPlayer.attachMedia(videoEl);
        hlsPlayer.on(Hls.Events.MANIFEST_PARSED, () => videoEl.play().catch(() => {}));
        // Penanganan error cerdas: coba proxy backend jika CORS, atau auto-switch jika mati dari pusat
        hlsPlayer.on(Hls.Events.ERROR, (_, data) => {
          if (data.fatal) {
            // Coba via Backend Proxy untuk bypass CORS browser jika belum via proxy
            if (!streamUrl.includes('/api/v1/proxy-stream')) {
              const proxyUrl = `/api/v1/proxy-stream?url=${encodeURIComponent(streamUrl)}`;
              console.log('Stream langsung gagal CORS, mencoba via Backend Proxy:', proxyUrl);
              hlsPlayer.loadSource(proxyUrl);
              hlsPlayer.attachMedia(videoEl);
              return;
            }

            // Jika via proxy juga gagal, berarti kamera ini memang OFFLINE di server pusat
            hideAll();
            console.warn(`Kamera ID ${activeCctvIndex} terdeteksi offline. Menyaring dari daftar aktif...`);
            
            // Hapus kamera offline ini dari daftar aktif (tidak dimunculkan ke user)
            CCTV_CAMERAS = CCTV_CAMERAS.filter(c => c.id !== activeCctvIndex);
            updateCctvDropdown();
            renderCameraMarkers();
            
            // Otomatis pindah ke kamera online berikutnya yang aktif
            if (CCTV_CAMERAS.length > 0) {
              changeCCTV(CCTV_CAMERAS[0].id);
            }
          }
        });
      } else if (videoEl.canPlayType('application/vnd.apple.mpegurl')) {
        videoEl.src = streamUrl;
        videoEl.play().catch(() => {});
      } else {
        // Fallback langsung ke MJPEG
        hideAll();
        if (streamImg) { streamImg.classList.remove('hidden'); streamImg.src = `/api/v1/cctv/${activeCctvIndex}/stream`; }
      }
    }
    return;
  }

  // 3. embed.html / iframe-able streams (Balitower JSC, LiveApp, rtsp.me, jid.jasamarga.com, dll)
  const iframePatterns = ['embed.html', 'embed/', '/view/stre', 'rtsp.me/embed', 'jid.jasamarga.com', 'LiveApp'];
  if (iframePatterns.some(p => streamUrl.includes(p))) {
    hideAll();
    if (iframeEl) {
      iframeEl.classList.remove('hidden');
      iframeEl.src = streamUrl;
    }
    if (displayBadge) displayBadge.innerText = streamUrl;
    return;
  }

  // 4. Fallback: synthetic MJPEG backend
  hideAll();
  if (streamImg) {
    streamImg.classList.remove('hidden');
    streamImg.src = `/api/v1/cctv/${activeCctvIndex}/stream`;
  }
  if (fsStreamImg) fsStreamImg.src = `/api/v1/cctv/${activeCctvIndex}/stream`;
}

// Ganti Lapisan Peta Dinamis (Google Maps Roadmap, Satelit HD, Dark)
function setMapLayer(type) {
  if (!map || !MAP_STYLES[type]) return;
  if (tileLayer) map.removeLayer(tileLayer);
  currentLayerType = type;
  const cfg = MAP_STYLES[type];
  tileLayer = L.tileLayer(cfg.url, cfg.options).addTo(map);
  tileLayer.bringToBack();
  showNotification(cfg.name, `Tampilan peta beralih ke ${cfg.name}.`);
  updateLayerSelectorUI();
}

// 1. MAP INITIALIZATION FOR JAKARTA & KOTA BEKASI
function initMap() {
  const mapCenter = [-6.2250, 106.8900];
  map = L.map('map', {
    preferCanvas: true,
    zoomControl: false,
    attributionControl: false
  }).setView(mapCenter, 12);

  // Tampilan Default: Google Maps Standard Roadmap (Super Ringan, 0ms Lag, Familiar)
  const cfg = MAP_STYLES.google;
  tileLayer = L.tileLayer(cfg.url, cfg.options).addTo(map);

  L.control.zoom({ position: 'bottomright' }).addTo(map);

  // Render visualisasi titik GPS pengguna langsung di peta
  renderUserGpsMarker(currentOriginCoords[0], currentOriginCoords[1], 80);

  if (isRouteActive && currentDestinationCoords) {
    renderRoutes();
    addOriginDestinationMarkers();
  }
  renderCameraMarkers();

  // Klik biasa di peta hanya menutup dropdown pencarian (tidak memunculkan popup)
  map.on('click', () => {
    const dd = document.getElementById('searchResultsDropdown');
    if (dd) dd.classList.add('hidden');
  });

  // Klik kanan (atau tekan tahan di HP) baru memunculkan popup Pilih Titik di Peta
  map.on('contextmenu', (e) => {
    if (e.originalEvent && e.originalEvent.target && e.originalEvent.target.closest && e.originalEvent.target.closest('.leaflet-marker-icon')) {
      return;
    }
    showSetDestinationPopup(e.latlng.lat, e.latlng.lng);
  });

  // Viewport-based LOD marker culling (Anti-Lag: Hanya render CCTV yang terlihat di layar pengguna)
  let markerRenderDebounce = null;
  const onMapViewportChanged = () => {
    if (markerRenderDebounce) clearTimeout(markerRenderDebounce);
    markerRenderDebounce = setTimeout(() => {
      renderCameraMarkers();
    }, 280);
  };
  map.on('moveend', onMapViewportChanged);
  map.on('zoomend', onMapViewportChanged);

  window.addEventListener('resize', () => {
    if (map) map.invalidateSize();
  });
}

function renderBackgroundTrafficNetwork() {
  // Dihapus sesuai permintaan pengguna: hanya rute aktif yang ditampilkan di peta
  roadNetworkPolylines.forEach(layer => map.removeLayer(layer));
  roadNetworkPolylines = [];
}

// ============================================================================
// GEOLOCATION (BROWSER GPS API) & REAL-TIME NAVIGATION ENGINE
// ============================================================================
function initGeolocation(forceFreshScan = true) {
  const originInput = document.getElementById('inputOrigin');
  if (originInput && !userLocation) {
    originInput.value = "Mencari Lokasi Anda...";
  }

  // Tampilkan visualisasi marker GPS awal di peta jika belum ada
  if (!userMarker && map) {
    renderUserGpsMarker(currentOriginCoords[0], currentOriginCoords[1], 100);
  }

  if (!navigator.geolocation) {
    fallbackToIpGeolocation("Browser tidak mendukung sensor GPS.");
    return;
  }

  showNotification("Memindai Lokasi Presisi...", "Menghubungkan ke GPS satelit / Wi-Fi akurasi tinggi...");

  // Prioritaskan enableHighAccuracy: true dengan maximumAge: 0 untuk membaca sinyal Wi-Fi & GPS riil (bukan IP gateway ISP)
  navigator.geolocation.getCurrentPosition(
    (pos) => {
      onGpsSuccess(pos, true);
    },
    (err) => {
      console.warn("High-accuracy GPS not immediately available, trying standard network mode...", err);
      navigator.geolocation.getCurrentPosition(
        (pos2) => {
          onGpsSuccess(pos2, true);
        },
        (err2) => {
          console.warn("Standard network GPS failed, using IP fallback...", err2);
          fallbackToIpGeolocation(err2.message);
        },
        {
          enableHighAccuracy: false,
          timeout: 8000,
          maximumAge: 10000
        }
      );
    },
    {
      enableHighAccuracy: true,
      timeout: 12000,
      maximumAge: 0 // Wajib 0 agar tidak mengambil cache ISP lama
    }
  );
}

// Fallback otomatis ke IP Geolocation jika GPS browser belum diizinkan / laptop tidak punya chip satelit GPS
async function fallbackToIpGeolocation(reason) {
  try {
    const res = await fetch('https://ipwho.is/');
    if (res.ok) {
      const data = await res.json();
      if (data && data.success !== false && data.latitude && data.longitude) {
        onGpsSuccess({
          coords: {
            latitude: data.latitude,
            longitude: data.longitude,
            accuracy: 450
          }
        }, true);
        const locName = [data.city, data.region].filter(Boolean).join(', ') || 'Lokasi Terdeteksi';
        showNotification("Lokasi Terdeteksi (Jaringan)", `Lokasi Anda: ${locName}`);
        return;
      }
    }
  } catch (e) {
    console.debug('IP geolocation fallback error:', e);
  }

  // Jika semua gagal, gunakan posisi default Jakarta Pusat (Monas)
  onGpsError({ code: 1, message: reason || "Izin lokasi belum diberikan" });
}

// Reverse Geocoding via Mapbox Geocoding API & OpenStreetMap (OSM)
// Mengubah koordinat (latitude, longitude) menjadi nama jalan / tempat nyata berakurasi tinggi
async function reverseGeocode(lat, lng) {
  try {
    // 1. Prioritaskan Mapbox Geocoding API (Sangat akurat, cepat, dan tanpa rate-limit)
    const mapboxUrl = `https://api.mapbox.com/geocoding/v5/mapbox.places/${lng},${lat}.json?types=address,poi,neighborhood,locality&access_token=${MAPBOX_ACCESS_TOKEN}`;
    const mbRes = await fetch(mapboxUrl);
    if (mbRes.ok) {
      const mbData = await mbRes.json();
      if (mbData.features && mbData.features.length > 0) {
        const feat = mbData.features[0];
        return feat.text || feat.place_name.split(',')[0];
      }
    }
  } catch (err) {
    console.debug('Mapbox geocoding fallback:', err);
  }

  // 2. Fallback ke OpenStreetMap Nominatim jika offline
  try {
    const res = await fetch(`https://nominatim.openstreetmap.org/reverse?format=json&lat=${lat}&lon=${lng}&zoom=18&addressdetails=1`, {
      headers: { 'Accept-Language': 'id' }
    });
    if (!res.ok) return null;
    const data = await res.json();
    const addr = data.address || {};
    const road = addr.road || addr.pedestrian || addr.footway || addr.path || addr.suburb || addr.neighbourhood || addr.village;
    const city = addr.city || addr.city_district || addr.regency || addr.town || addr.county || '';
    if (road && city) return `${road}, ${city}`;
    if (road) return road;
    if (data.display_name) return data.display_name.split(',').slice(0, 2).join(',');
    return null;
  } catch (err) {
    return null;
  }
}

function onGpsSuccess(pos, shouldFlyTo = false) {
  const { latitude, longitude, accuracy } = pos.coords;
  userLocation = { lat: latitude, lng: longitude, accuracy: accuracy || 50 };
  currentOriginCoords = [latitude, longitude];
  currentOriginName = "Lokasi Anda saat ini (GPS)";

  // Update input text & accuracy badge
  const originInput = document.getElementById('inputOrigin');
  if (originInput) {
    originInput.value = currentOriginName;
    // Ambil nama jalan riil via Reverse Geocoding
    reverseGeocode(latitude, longitude).then(streetName => {
      if (streetName && originInput) {
        currentOriginName = streetName;
        originInput.value = streetName;
      }
    });
  }

  const badge = document.getElementById('gpsAccuracyBadge');
  const text = document.getElementById('gpsAccuracyText');
  if (badge && text) {
    badge.classList.remove('hidden');
    text.innerText = `±${Math.round(accuracy || 50)}m`;
  }

  const dot = document.getElementById('gpsActiveDot');
  if (dot) dot.classList.remove('hidden');

  renderUserGpsMarker(latitude, longitude, accuracy || 50);

  if (shouldFlyTo && map) {
    map.flyTo([latitude, longitude], 15, { duration: 1.2 });
  }

  // Recalculate routes dynamically from user GPS to destination jika mode rute sedang aktif
  if (isRouteActive && currentDestinationCoords) {
    recalculateRoutesFromGps();
  }

  showNotification("GPS Terhubung", `Lokasi Anda aktif (±${Math.round(accuracy || 50)}m).`);
}

function onGpsError(err) {
  console.warn("GPS Error / Denied:", err.message);
  let msg = "Izin lokasi belum aktif. Anda dapat mengklik ikon izin lokasi di browser atau menggeser pin biru.";
  if (err.code === 2) msg = "Sinyal GPS perangkat lemah. Menggunakan titik awal default.";
  else if (err.code === 3) msg = "Pencarian GPS timeout. Menggunakan estimasi jaringan.";

  userLocation = { lat: currentOriginCoords[0], lng: currentOriginCoords[1], accuracy: 120 };
  renderUserGpsMarker(currentOriginCoords[0], currentOriginCoords[1], 120);

  const originInput = document.getElementById('inputOrigin');
  if (originInput) {
    originInput.value = "Jakarta Pusat (Monas)";
  }

  showNotification("Status Lokasi", msg, "warning");
}

function renderUserGpsMarker(lat, lng, accuracy) {
  if (!map) return;

  // 1. Accuracy Circle (Translucent Blue Area)
  if (userAccuracyCircle) {
    userAccuracyCircle.setLatLng([lat, lng]);
    userAccuracyCircle.setRadius(accuracy || 30);
  } else {
    userAccuracyCircle = L.circle([lat, lng], {
      radius: accuracy || 30,
      color: '#3b82f6',
      weight: 1.5,
      opacity: 0.65,
      fillColor: '#60a5fa',
      fillOpacity: 0.12
    }).addTo(map);
  }

  // 2. High-Precision User Location GPS Dot (Pulse Radar)
  if (userMarker) {
    userMarker.setLatLng([lat, lng]);
  } else {
    const userGpsIcon = L.divIcon({
      className: 'custom-user-gps-pin',
      html: `
        <div class="relative flex items-center justify-center">
          <div class="w-10 h-10 rounded-full bg-blue-500/35 gps-radar absolute"></div>
          <div class="w-6 h-6 rounded-full bg-blue-600 border-2 border-white shadow-2xl flex items-center justify-center z-10">
            <div class="w-2.5 h-2.5 rounded-full bg-white shadow animate-pulse"></div>
          </div>
        </div>
      `,
      iconSize: [40, 40],
      iconAnchor: [20, 20]
    });

    userMarker = L.marker([lat, lng], { 
      icon: userGpsIcon, 
      zIndexOffset: 1000,
      draggable: true,
      autoPan: true
    }).addTo(map);

    userMarker.on('dragend', async (e) => {
      const p = e.target.getLatLng();
      const streetName = await reverseGeocode(p.lat, p.lng);
      setCustomOrigin(p.lat, p.lng, streetName);
    });

    userMarker.bindTooltip(`
      <div class="p-1">
        <b class="text-blue-400 font-bold">📍 Lokasi Anda (Bisa Digeser)</b><br/>
        <span class="text-xs text-slate-300">Lat: ${lat.toFixed(5)}, Lng: ${lng.toFixed(5)}</span><br/>
        <span class="text-[10px] text-emerald-400">Akurasi Perangkat: ±${Math.round(accuracy)} meter</span><br/>
        <span class="text-[9px] text-slate-400 italic">Geser pin ini jika posisi GPS kurang presisi</span>
      </div>
    `, {
      direction: 'top',
      className: 'bg-surface-850 text-slate-100 border border-blue-500/30 rounded-xl shadow-xl'
    });
  }

  // Remove static origin marker if GPS is active
  if (originMarker) {
    map.removeLayer(originMarker);
    originMarker = null;
  }
}

function recenterToUserGps() {
  showNotification("Memindai Ulang Lokasi...", "Memperbarui koordinat presisi tinggi perangkat Anda...");
  initGeolocation(true);
}

function toggleLiveTracking() {
  if (isLiveTrackingActive) {
    // Nonaktifkan
    if (watchPositionId !== null) {
      navigator.geolocation.clearWatch(watchPositionId);
      watchPositionId = null;
    }
    isLiveTrackingActive = false;
    const btn = document.getElementById('btnToggleTracking');
    const badge = document.getElementById('trackingLiveBadge');
    const icon = document.getElementById('iconTracking');
    if (btn) btn.classList.remove('border-emerald-500/70', 'bg-emerald-500/10');
    if (badge) badge.classList.add('hidden');
    if (icon) {
      icon.classList.remove('text-emerald-400');
      icon.classList.add('text-slate-400');
    }
    showNotification("Live Tracking Dimatikan", "Pembaruan lokasi real-time dihentikan.");
  } else {
    // Aktifkan
    if (!navigator.geolocation) {
      showNotification("GPS Tidak Didukung", "Browser Anda tidak mendukung live tracking.", "warning");
      return;
    }

    isLiveTrackingActive = true;
    const btn = document.getElementById('btnToggleTracking');
    const badge = document.getElementById('trackingLiveBadge');
    const icon = document.getElementById('iconTracking');
    if (btn) btn.classList.add('border-emerald-500/70', 'bg-emerald-500/10');
    if (badge) badge.classList.remove('hidden');
    if (icon) {
      icon.classList.remove('text-slate-400');
      icon.classList.add('text-emerald-400');
    }

    showNotification("Live Tracking Aktif", "Posisi Anda diperbarui berkala selama perjalanan.");

    watchPositionId = navigator.geolocation.watchPosition(
      (pos) => {
        onGpsSuccess(pos, false);
        if (map && userLocation) {
          if (!map.getBounds().contains([pos.coords.latitude, pos.coords.longitude])) {
            map.panTo([pos.coords.latitude, pos.coords.longitude]);
          }
        }
      },
      (err) => {
        console.warn("Live tracking watch error:", err);
      },
      {
        enableHighAccuracy: true,
        timeout: 10000,
        maximumAge: 3000
      }
    );
  }
}

function addOriginDestinationMarkers() {
  // 1. Origin Marker (jika GPS belum aktif)
  if (!userLocation) {
    const originIcon = L.divIcon({
      className: 'custom-pin origin-pin',
      html: `
        <div class="relative flex items-center justify-center">
          <div class="w-8 h-8 rounded-full bg-blue-500/40 pulse-ring absolute"></div>
          <div class="w-7 h-7 rounded-full bg-blue-600 border-2 border-white shadow-xl flex items-center justify-center text-white">
            <svg class="w-3.5 h-3.5 fill-current" viewBox="0 0 24 24"><path d="M12 2C8.13 2 5 5.13 5 9c0 5.25 7 13 7 13s7-7.75 7-13c0-3.87-3.13-7-7-7zm0 9.5c-1.38 0-2.5-1.12-2.5-2.5s1.12-2.5 2.5-2.5 2.5 1.12 2.5 2.5-1.12 2.5-2.5 2.5z"/></svg>
          </div>
        </div>
      `,
      iconSize: [32, 32],
      iconAnchor: [16, 16]
    });

    if (originMarker) map.removeLayer(originMarker);
    originMarker = L.marker(currentOriginCoords, { icon: originIcon }).addTo(map);
    originMarker.bindTooltip("<b>Titik Awal:</b> Jakarta (Cawang / Monas)", {
      direction: 'top',
      className: 'bg-surface-800 text-white border-surface-700'
    });
  }

  // 2. Destination Marker (Titik Tujuan)
  const destIcon = L.divIcon({
    className: 'custom-pin dest-pin',
    html: `
      <div class="relative flex items-center justify-center">
        <div class="w-8 h-8 rounded-full bg-red-500/40 pulse-ring absolute"></div>
        <div class="w-7 h-7 rounded-full bg-red-600 border-2 border-white shadow-xl flex items-center justify-center text-white font-bold text-xs">
          🏁
        </div>
      </div>
    `,
    iconSize: [32, 32],
    iconAnchor: [16, 16]
  });

  if (destMarker) {
    map.removeLayer(destMarker);
    destMarker = null;
  }
  if (!currentDestinationCoords) return;

  destMarker = L.marker(currentDestinationCoords, { icon: destIcon }).addTo(map);
  const destName = document.getElementById('inputDestination')?.value || currentDestinationName || "Titik Tujuan";
  destMarker.bindTooltip(`<b>Tujuan:</b> ${destName}`, {
    direction: 'top',
    className: 'bg-surface-800 text-white border-surface-700'
  });
}

let currentTransportMode = 'car'; // 'car' | 'motorcycle' | 'krl' | 'walking'
let allowTollForCar = false;

window.setTransportMode = function(mode) {
  currentTransportMode = mode || 'car';
  if (currentTransportMode !== 'car') {
    allowTollForCar = false;
    const cb = document.getElementById('toggleAllowToll');
    if (cb) cb.checked = false;
    const lbl = document.getElementById('tollToggleLabel');
    if (lbl) lbl.innerText = 'OFF';
  }
  document.querySelectorAll('.transport-mode-btn').forEach(btn => {
    const isAct = btn.getAttribute('data-mode') === currentTransportMode;
    btn.className = isAct
      ? 'transport-mode-btn py-1.5 px-1 rounded-xl border border-blue-500/70 bg-blue-600/20 text-white text-[11px] font-bold flex flex-col items-center gap-0.5 transition'
      : 'transport-mode-btn py-1.5 px-1 rounded-xl border border-surface-700 bg-surface-800/70 text-slate-300 hover:text-white text-[11px] font-semibold flex flex-col items-center gap-0.5 transition';
  });
  activeRouteIndex = 0;
  if (isRouteActive && currentDestinationCoords) {
    recalculateRoutesFromGps();
  }
};

window.toggleAllowToll = function(checked) {
  allowTollForCar = Boolean(checked);
  const lbl = document.getElementById('tollToggleLabel');
  if (lbl) {
    lbl.innerText = allowTollForCar ? 'ON' : 'OFF';
    lbl.className = allowTollForCar
      ? 'text-[10px] font-bold text-blue-400'
      : 'text-[10px] font-bold text-slate-400';
  }
  activeRouteIndex = 0;
  if (isRouteActive && currentDestinationCoords) {
    recalculateRoutesFromGps();
  }
};

async function fetchRoadRoutesFromApi(start, dest, via = null) {
  const params = new URLSearchParams({
    start_lat: String(start[0]),
    start_lng: String(start[1]),
    end_lat: String(dest[0]),
    end_lng: String(dest[1]),
    alternatives: via ? 'false' : 'true',
    mode: currentTransportMode,
    allow_toll: currentTransportMode === 'car' && allowTollForCar ? 'true' : 'false',
  });
  if (via) {
    params.set('via_lat', String(via[0]));
    params.set('via_lng', String(via[1]));
  }

  // 1. Primary: Backend Multi-Modal OSRM / KRL Proxy
  try {
    const res = await fetch(`/api/v1/route?${params.toString()}`);
    if (res.ok) {
      const data = await res.json();
      if (data.status === 'ok' && Array.isArray(data.routes) && data.routes.length > 0) {
        return {
          routes: data.routes,
          canOfferToll: Boolean(data.can_offer_toll),
        };
      }
    }
  } catch (err) {
    console.debug('Backend /api/v1/route error:', err);
  }

  // 2. Fallback langsung ke OSRM publik jika backend proxy timeout
  try {
    const coordStr = via
      ? `${start[1]},${start[0]};${via[1]},${via[0]};${dest[1]},${dest[0]}`
      : `${start[1]},${start[0]};${dest[1]},${dest[0]}`;
    const osrmUrl = `https://router.project-osrm.org/route/v1/driving/${coordStr}?overview=full&geometries=geojson&steps=true&alternatives=${via ? 'false' : 'true'}`;
    const res = await fetch(osrmUrl);
    if (res.ok) {
      const data = await res.json();
      if (data.routes && data.routes.length > 0) {
        const mapped = data.routes.map((r, rIdx) => {
          const steps = [];
          (r.legs || []).forEach((leg) => {
            (leg.steps || []).forEach((st) => {
              const loc = st.maneuver?.location;
              if (loc && loc.length >= 2) {
                steps.push({
                  lat: loc[1],
                  lng: loc[0],
                  instruction: st.name ? `Ikuti ${st.name}` : 'Lurus terus mengikuti jalan',
                  road: st.name || 'Jalan Raya',
                  distance_m: st.distance || 0,
                });
              }
            });
          });
          const mainRoad = steps[0]?.road || 'Jalan Utama';
          return {
            coords: r.geometry.coordinates.map((pt) => [pt[1], pt[0]]),
            distance_m: r.distance,
            distance_km: Number((r.distance / 1000).toFixed(2)),
            duration_s: r.duration,
            duration_min: Math.max(1, Math.round(r.duration / 60)),
            summary: mainRoad,
            label: rIdx === 0 ? `Rute Tercepat (${mainRoad})` : `Alternatif ${rIdx} (${mainRoad})`,
            badge: 'Jalan Biasa',
            steps,
          };
        });
        return { routes: mapped, canOfferToll: currentTransportMode === 'car' && mapped[0].distance_km >= 6 };
      }
    }
  } catch (err) {
    console.debug('Direct OSRM error:', err);
  }

  return null;
}

async function recalculateRoutesFromGps() {
  if (!isRouteActive || !currentDestinationCoords) {
    clearRoutes();
    return;
  }
  const start = currentOriginCoords;
  const dest = currentDestinationCoords;

  const routeResp = await fetchRoadRoutesFromApi(start, dest);
  if (routeResp && routeResp.routes && routeResp.routes.length > 0) {
    const roadRoutes = routeResp.routes;
    if (activeRouteIndex >= roadRoutes.length) activeRouteIndex = 0;

    // Tampilkan opsi "Lewat Tol" HANYA untuk Mobil jarak jauh (>= 6 km)
    const tollBar = document.getElementById('tollToggleBar');
    if (tollBar) {
      if (routeResp.canOfferToll && currentTransportMode === 'car') {
        tollBar.classList.remove('hidden');
      } else {
        tollBar.classList.add('hidden');
      }
    }

    const optBadge = document.getElementById('routeOptionCountBadge');
    if (optBadge) optBadge.innerText = `${roadRoutes.length} Opsi`;

    ROUTE_DATA.forEach((slot, idx) => {
      const cardEl = document.getElementById(`routeCard${idx}`);
      if (idx < roadRoutes.length) {
        const src = roadRoutes[idx];
        slot.name = src.label || `Rute ${idx + 1} (${src.summary || 'Jalan Raya'})`;
        slot.coords = src.coords;
        slot.steps = src.steps || [];
        slot.distance = `${src.distance_km.toFixed(1)} km`;
        slot.time = `${src.duration_min} min`;
        slot.roadSummary = src.summary || slot.name;
        slot.isDetour = false;

        if (cardEl) cardEl.classList.remove('hidden');
        const nameEl = document.getElementById(`route${idx}Name`);
        if (nameEl) nameEl.innerText = slot.name;
        const badgeEl = document.getElementById(`route${idx}Badge`);
        if (badgeEl && src.badge) badgeEl.innerText = src.badge;
        const tdEl = document.getElementById(`route${idx}TimeDist`);
        if (tdEl) tdEl.innerHTML = `${slot.time} <span class="text-slate-500 font-normal">•</span> ${slot.distance}`;
      } else {
        slot.coords = [];
        if (cardEl) cardEl.classList.add('hidden');
      }
    });

    const selRoute = ROUTE_DATA[activeRouteIndex];
    if (selRoute) {
      const activeNameEl = document.getElementById('badgeActiveRouteName');
      const distEl = document.getElementById('routeDetailDistance');
      const timeEl = document.getElementById('routeDetailTime');
      if (activeNameEl) activeNameEl.innerText = selRoute.name;
      if (distEl) distEl.innerText = `${selRoute.distance} >`;
      if (timeEl) timeEl.innerText = `${selRoute.time} >`;
    }

    renderRoutes();
    addOriginDestinationMarkers();
    return;
  }

  // Fallback Haversine hanya jika benar-benar offline tanpa koneksi internet
  const dLat = (dest[0] - start[0]) * Math.PI / 180;
  const dLon = (dest[1] - start[1]) * Math.PI / 180;
  const a = Math.sin(dLat/2) * Math.sin(dLat/2) +
            Math.cos(start[0] * Math.PI / 180) * Math.cos(dest[0] * Math.PI / 180) *
            Math.sin(dLon/2) * Math.sin(dLon/2);
  const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1-a));
  const straightDistKm = 6371 * c;
  const roadDistKm = Math.max(1.0, straightDistKm * 1.28).toFixed(1);

  // Titik belok realistis mengikuti koridor jalan
  const midLat = (start[0] + dest[0]) / 2;
  const midLon = (start[1] + dest[1]) / 2;

  // Rute 0 (Tol / Jalur Bebas Hambatan)
  ROUTE_DATA[0].coords = [
    start,
    [start[0] + (midLat - start[0]) * 0.45, start[1] + (midLon - start[1]) * 0.55],
    [midLat, midLon],
    [midLat + (dest[0] - midLat) * 0.6, midLon + (dest[1] - midLon) * 0.4],
    dest
  ];
  ROUTE_DATA[0].distance = `${roadDistKm} km`;
  const estMinutes0 = Math.max(8, Math.round(parseFloat(roadDistKm) / 32 * 60));
  ROUTE_DATA[0].time = `${estMinutes0} min`;

  // Rute 1 (Arteri Sekunder)
  const roadDistKm1 = (straightDistKm * 1.42).toFixed(1);
  ROUTE_DATA[1].coords = [
    start,
    [start[0] + (midLat - start[0]) * 0.3, start[1] + (midLon - start[1]) * 0.7],
    [midLat - 0.008, midLon + 0.005],
    [dest[0] - 0.005, dest[1] - 0.015],
    dest
  ];
  ROUTE_DATA[1].distance = `${roadDistKm1} km`;
  const estMinutes1 = Math.max(12, Math.round(parseFloat(roadDistKm1) / 25 * 60));
  ROUTE_DATA[1].time = `${estMinutes1} min`;

  // Rute 2 (Alternatif Utara)
  const roadDistKm2 = (straightDistKm * 1.55).toFixed(1);
  ROUTE_DATA[2].coords = [
    start,
    [start[0] + 0.012, start[1] + (midLon - start[1]) * 0.4],
    [midLat + 0.015, midLon],
    [dest[0] + 0.008, dest[1] - 0.02],
    dest
  ];
  ROUTE_DATA[2].distance = `${roadDistKm2} km`;
  const estMinutes2 = Math.max(15, Math.round(parseFloat(roadDistKm2) / 22 * 60));
  ROUTE_DATA[2].time = `${estMinutes2} min`;

  // Perbarui tampilan teks kartu rute di UI
  const r0El = document.getElementById('route0TimeDist');
  const r1El = document.getElementById('route1TimeDist');
  const r2El = document.getElementById('route2TimeDist');
  if (r0El) r0El.innerHTML = `${estMinutes0} min <span class="text-slate-500 font-normal">•</span> ${roadDistKm} km`;
  if (r1El) r1El.innerHTML = `${estMinutes1} min <span class="text-slate-600 font-normal">•</span> ${roadDistKm1} km`;
  if (r2El) r2El.innerHTML = `${estMinutes2} min <span class="text-slate-600 font-normal">•</span> ${roadDistKm2} km`;

  const selRoute = ROUTE_DATA[activeRouteIndex];
  if (selRoute) {
    const distEl = document.getElementById('routeDetailDistance');
    const timeEl = document.getElementById('routeDetailTime');
    if (distEl) distEl.innerText = `${selRoute.distance} >`;
    if (timeEl) timeEl.innerText = `${selRoute.time} >`;
  }

  renderRoutes();
  addOriginDestinationMarkers();
}

function showSetDestinationPopup(lat, lng) {
  const initialContent = `
    <div class="p-2 space-y-2 text-slate-100 min-w-[220px]">
      <div class="flex items-center space-x-1.5 text-xs font-bold text-indigo-400">
        <span>📍</span>
        <span>Pilih Titik di Peta</span>
      </div>
      <p id="popupStreetName" class="text-xs font-semibold text-white">Mencari nama tempat...</p>
      <div class="grid grid-cols-2 gap-1.5 pt-1">
        <button id="btnSetOriginPopup" onclick="setCustomOrigin(${lat}, ${lng})" class="py-1.5 px-2 bg-blue-600 hover:bg-blue-500 text-white font-bold text-[11px] rounded-lg shadow transition active:scale-95 flex items-center justify-center gap-1">
          <span>🔵 Set Titik Awal</span>
        </button>
        <button id="btnSetDestPopup" onclick="setCustomDestination(${lat}, ${lng})" class="py-1.5 px-2 bg-gradient-to-r from-red-600 to-rose-600 hover:from-red-500 hover:to-rose-500 text-white font-bold text-[11px] rounded-lg shadow transition active:scale-95 flex items-center justify-center gap-1">
          <span>🏁 Set Tujuan</span>
        </button>
      </div>
    </div>
  `;

  const popup = L.popup({
    className: 'bg-surface-850 text-slate-100 border border-surface-700/80 rounded-xl shadow-2xl'
  })
    .setLatLng([lat, lng])
    .setContent(initialContent)
    .openOn(map);

  // Ambil nama jalan riil via Reverse Geocoding
  reverseGeocode(lat, lng).then(streetName => {
    const streetEl = document.getElementById('popupStreetName');
    const btnDest = document.getElementById('btnSetDestPopup');
    const btnOrig = document.getElementById('btnSetOriginPopup');
    if (streetEl && streetName) {
      streetEl.innerText = streetName;
      const cleanName = streetName.replace(/"/g, '');
      if (btnDest) btnDest.setAttribute('onclick', `setCustomDestination(${lat}, ${lng}, "${cleanName}")`);
      if (btnOrig) btnOrig.setAttribute('onclick', `setCustomOrigin(${lat}, ${lng}, "${cleanName}")`);
    } else if (streetEl) {
      streetEl.innerText = `Koordinat: ${lat.toFixed(4)}, ${lng.toFixed(4)}`;
    }
  });
}

window.setCustomOrigin = function(lat, lng, name) {
  currentOriginCoords = [lat, lng];
  userLocation = { lat, lng, accuracy: 5 };
  const originName = name || `Titik Peta (${lat.toFixed(4)}, ${lng.toFixed(4)})`;
  const originInput = document.getElementById('inputOrigin');
  if (originInput) originInput.value = originName;

  renderUserGpsMarker(lat, lng, 10);
  map.closePopup();
  recalculateRoutesFromGps();
  showNotification("Titik Awal Disesuaikan", `Lokasi keberangkatan diatur ke: ${originName}`);
};

window.setCustomDestination = function(lat, lng, name) {
  const destName = name || `Titik Peta (${lat.toFixed(4)}, ${lng.toFixed(4)})`;
  map.closePopup();
  openDirectionsMode({
    name: destName,
    lat: lat,
    lng: lng,
    category: "Titik Lokasi Peta",
    icon: "📍",
    address: `Koordinat: ${lat.toFixed(4)}, ${lng.toFixed(4)}`
  });
};

function clearRoutes() {
  routePolylines.forEach(layer => map.removeLayer(layer));
  routePolylines = [];
  if (destMarker) {
    map.removeLayer(destMarker);
    destMarker = null;
  }
}

function renderRoutes() {
  routePolylines.forEach(layer => map.removeLayer(layer));
  routePolylines = [];

  if (!isRouteActive || !currentDestinationCoords) return;

  // Hanya tampilkan satu rute yang diminta/dipilih oleh pengguna
  const activeRoute = ROUTE_DATA[activeRouteIndex];
  if (!activeRoute || !activeRoute.coords || activeRoute.coords.length === 0) return;

  const isDetour = !!activeRoute.isDetour;
  const glowColor = isDetour ? '#10b981' : '#6366f1';
  let strokeColor = isDetour ? '#10b981' : ((isJamSimulated && activeRouteIndex === 0) ? '#ef4444' : '#0284c7');

  const glowLine = L.polyline(activeRoute.coords, {
    color: glowColor,
    weight: 10,
    opacity: 0.35,
    lineCap: 'round',
    lineJoin: 'round'
  }).addTo(map);
  routePolylines.push(glowLine);

  const mainLine = L.polyline(activeRoute.coords, {
    color: strokeColor,
    weight: 6,
    opacity: 0.95,
    lineCap: 'round',
    lineJoin: 'round'
  }).addTo(map);

  routePolylines.push(mainLine);
}

function renderCameraMarkers() {
  if (!map) return;
  cameraMarkers.forEach(m => map.removeLayer(m));
  cameraMarkers = [];

  // Gunakan radius dinamis: saat zoom dekat (lingkungan sempit), perluas radius pencarian
  // agar kamera di jalan protokol sekitar tetap terlihat dan tidak hilang dari pandangan
  const zoom = map.getZoom();
  const padRatio = zoom >= 14 ? 0.8 : (zoom >= 12 ? 0.35 : 0.15);
  const bounds = map.getBounds().pad(padRatio);
  const maxMarkers = zoom < 11 ? 25 : (zoom < 13 ? 40 : 60);

  const filtered = CCTV_CAMERAS.filter(c => {
    const matchReg = currentRegion === 'ALL' || c.region === currentRegion;
    const matchSearch = !currentSearchQuery || 
      c.name.toLowerCase().includes(currentSearchQuery) || 
      c.code.toLowerCase().includes(currentSearchQuery) || 
      c.agency.toLowerCase().includes(currentSearchQuery);
    return matchReg && matchSearch;
  });

  // Level of Detail (LOD) Culling: Pilih kamera dalam viewport
  const visibleCams = [];
  let activeCamObj = null;

  for (let i = 0; i < filtered.length; i++) {
    const c = filtered[i];
    if (c.id === activeCctvIndex) {
      activeCamObj = c;
    } else if (bounds.contains(c.coords)) {
      visibleCams.push(c);
      if (visibleCams.length >= maxMarkers) break;
    }
  }

  // JAMINAN CCTV TIDAK PERNAH KOSONG:
  // Jika di viewport saat ini belum ada CCTV (misal di gang/perumahan), ambil 20 CCTV terdekat dari pusat peta
  if (visibleCams.length < 8 && filtered.length > 0) {
    const center = map.getCenter();
    const sortedNearby = [...filtered].sort((a, b) => {
      const dA = (a.coords[0] - center.lat)**2 + (a.coords[1] - center.lng)**2;
      const dB = (b.coords[0] - center.lat)**2 + (b.coords[1] - center.lng)**2;
      return dA - dB;
    });
    for (let i = 0; i < Math.min(25, sortedNearby.length); i++) {
      if (!visibleCams.includes(sortedNearby[i])) {
        visibleCams.push(sortedNearby[i]);
      }
    }
  }

  // Kamera aktif selalu diikutsertakan
  if (activeCamObj && !visibleCams.includes(activeCamObj)) {
    visibleCams.unshift(activeCamObj);
  }

  visibleCams.forEach(cam => {
    const isSelected = cam.id === activeCctvIndex;

    if (isSelected) {
      // Active Camera Highlight Pin dengan logo CCTV bersinar
      const activeIcon = L.divIcon({
        className: 'cctv-pin-active',
        html: `
          <div class="relative flex items-center justify-center cursor-pointer group">
            <div class="w-12 h-12 rounded-full bg-blue-500/40 pulse-ring absolute"></div>
            <div class="w-8 h-8 rounded-full bg-blue-600 ring-4 ring-white shadow-2xl flex items-center justify-center text-white z-10">
              <svg class="w-4 h-4 fill-current text-white" viewBox="0 0 24 24"><path d="M17 10.5V7c0-.55-.45-1-1-1H4c-.55 0-1 .45-1 1v10c0 .55.45 1 1 1h12c.55 0 1-.45 1-1v-3.5l4 4v-11l-4 4z"/></svg>
            </div>
            <div class="absolute -top-7 whitespace-nowrap bg-surface-850/95 text-[10px] font-bold text-white px-2.5 py-0.5 rounded-full border border-blue-500/50 shadow-xl flex items-center gap-1 z-30">
              <span class="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse"></span>
              <span>CCTV Aktif</span>
            </div>
          </div>
        `,
        iconSize: [32, 32],
        iconAnchor: [16, 16]
      });

      const marker = L.marker(cam.coords, { icon: activeIcon, zIndexOffset: 1000 }).addTo(map);
      marker.bindTooltip(`
        <div class="px-2 py-1 text-xs">
          <div class="font-bold text-white">${cam.name}</div>
          <div class="text-[10px] text-slate-300 mt-0.5 flex items-center gap-1">
            <span class="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
            <span>${cam.agency} • ${cam.avgSpeed} km/jam</span>
          </div>
          <div class="text-[9px] text-sky-400 mt-0.5 font-semibold">Klik untuk lihat live stream & deteksi AI</div>
        </div>
      `, {
        direction: 'top',
        className: 'bg-surface-850 border border-surface-700 shadow-xl'
      });
      marker.on('click', () => showQuickCctvCard(cam.id));
      cameraMarkers.push(marker);
    } else {
      // Logo CCTV Resmi (Marker Kamera Seragam & Presisi, Menggantikan Buletan Berwarna)
      const camIcon = L.divIcon({
        className: 'cctv-cam-marker',
        html: `
          <div class="relative flex items-center justify-center cursor-pointer group transition-transform duration-200 hover:scale-125">
            <div class="w-7 h-7 rounded-full bg-slate-900 border-2 border-sky-400 shadow-xl flex items-center justify-center text-sky-300 ring-2 ring-black/60">
              <svg class="w-3.5 h-3.5 fill-current text-sky-300" viewBox="0 0 24 24">
                <path d="M17 10.5V7c0-.55-.45-1-1-1H4c-.55 0-1 .45-1 1v10c0 .55.45 1 1 1h12c.55 0 1-.45 1-1v-3.5l4 4v-11l-4 4z"/>
              </svg>
            </div>
            <div class="w-2 h-2 rounded-full bg-emerald-400 ring-1 ring-slate-950 absolute -top-0.5 -right-0.5 shadow-sm"></div>
          </div>
        `,
        iconSize: [28, 28],
        iconAnchor: [14, 14]
      });

      const marker = L.marker(cam.coords, {
        icon: camIcon,
        zIndexOffset: 100
      }).addTo(map);

      marker.bindTooltip(`
        <div class="px-2 py-1 text-xs">
          <div class="font-bold text-white">${cam.name}</div>
          <div class="text-[10px] text-slate-300 mt-0.5 flex items-center gap-1">
            <span class="w-1.5 h-1.5 rounded-full bg-sky-400"></span>
            <span>${cam.agency} • ${cam.avgSpeed} km/jam</span>
          </div>
          <div class="text-[9px] text-slate-300 mt-0.5">Status: <b class="text-sky-300">${cam.density}</b></div>
          <div class="text-[9px] text-sky-400 mt-0.5 font-semibold">Klik untuk lihat stream & kotak deteksi AI</div>
        </div>
      `, {
        direction: 'top',
        className: 'bg-surface-850 border border-surface-700 shadow-xl'
      });

      marker.on('click', () => showQuickCctvCard(cam.id));
      cameraMarkers.push(marker);
    }
  });
}

// 2. ROUTE SELECTION
function selectRoute(index) {
  activeRouteIndex = index;

  for (let i = 0; i < 3; i++) {
    const card = document.getElementById(`routeCard${i}`);
    const radio = card.querySelector('.radio-indicator');
    const radioDot = radio.querySelector('div');

    if (i === index) {
      card.className = "route-card cursor-pointer p-3 rounded-xl border border-indigo-500/80 bg-indigo-950/40 hover:bg-indigo-900/40 transition mb-2 shadow-md";
      radio.className = "radio-indicator w-4 h-4 rounded-full border-2 border-indigo-400 flex items-center justify-center";
      radioDot.className = "w-2 h-2 rounded-full bg-indigo-400";
    } else {
      card.className = "route-card cursor-pointer p-3 rounded-xl border border-surface-700/70 bg-surface-800/60 hover:bg-surface-750 transition mb-2";
      radio.className = "radio-indicator w-4 h-4 rounded-full border border-slate-500 flex items-center justify-center";
      radioDot.className = "w-2 h-2 rounded-full bg-transparent";
    }
  }

  const selectedRoute = ROUTE_DATA[index];

  const badgeName = document.getElementById('badgeActiveRouteName');
  if (badgeName) badgeName.innerText = selectedRoute.name.split('(')[0].trim();
  const distEl = document.getElementById('routeDetailDistance');
  if (distEl) distEl.innerText = `${selectedRoute.distance}`;
  const timeEl = document.getElementById('routeDetailTime');
  if (timeEl) timeEl.innerText = `${selectedRoute.time}`;

  const conditionBadge = document.getElementById('routeDetailConditionBadge');
  if (conditionBadge) {
    conditionBadge.innerText = selectedRoute.condition;
    if (selectedRoute.condition === 'Lancar') {
      conditionBadge.className = "px-2 py-0.5 rounded text-[11px] font-bold bg-emerald-500/20 text-emerald-400 border border-emerald-500/30";
    } else if (selectedRoute.condition === 'Ramai') {
      conditionBadge.className = "px-2 py-0.5 rounded text-[11px] font-bold bg-amber-500/20 text-amber-400 border border-amber-500/30";
    } else {
      conditionBadge.className = "px-2 py-0.5 rounded text-[11px] font-bold bg-orange-500/20 text-orange-400 border border-orange-500/30";
    }
  }

  const predBadge = document.getElementById('predictionBadge');
  if (predBadge) predBadge.innerText = selectedRoute.riskBadge;
  const predPct = document.getElementById('predictionPercentage');
  if (predPct) predPct.innerText = selectedRoute.risk;
  if (predBadge && predPct) {
    if (selectedRoute.riskBadge === 'Aman') {
      predBadge.className = "text-[9px] font-bold px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-400 border border-emerald-500/30";
      predPct.className = "text-xs font-bold text-emerald-400 font-mono";
    } else if (selectedRoute.riskBadge === 'Waspada') {
      predBadge.className = "text-[9px] font-bold px-2 py-0.5 rounded-full bg-amber-500/20 text-amber-400 border border-amber-500/30";
      predPct.className = "text-xs font-bold text-amber-400 font-mono";
    } else {
      predBadge.className = "text-[9px] font-bold px-2 py-0.5 rounded-full bg-blue-500/20 text-blue-400 border border-blue-500/30";
      predPct.className = "text-xs font-bold text-blue-400 font-mono";
    }
  }

  const recTitle = document.getElementById('recommendationTitle');
  if (recTitle) recTitle.innerText = selectedRoute.recommendationTitle;
  const recDesc = document.getElementById('recommendationDesc');
  if (recDesc) recDesc.innerText = `${selectedRoute.recommendationDesc} (${selectedRoute.coverageDesc})`;

  renderRoutes();
  drawPredictionChart();
}

// 3. CCTV CAMERA SWITCH & STREAM SYNCHRONIZATION
function changeCCTV(camId, startStream = true) {
  activeCctvIndex = parseInt(camId, 10);
  const cam = CCTV_CAMERAS.find(c => c.id === activeCctvIndex) || CCTV_CAMERAS[0];
  if (!cam) return;

  const selector = document.getElementById('cctvSelector');
  if (selector) selector.value = activeCctvIndex;
  
  const agency = document.getElementById('cctvAgency');
  if (agency) agency.innerText = cam.agency;
  const camName = document.getElementById('cctvCamName');
  if (camName) camName.innerText = cam.code;

  const countMobil = document.getElementById('countMobil');
  if (countMobil) countMobil.innerText = cam.mobil.toLocaleString('id-ID');
  const countMotor = document.getElementById('countMotor');
  if (countMotor) countMotor.innerText = cam.motor.toLocaleString('id-ID');
  const countBus = document.getElementById('countBus');
  if (countBus) countBus.innerText = cam.bus.toLocaleString('id-ID');
  const countTruk = document.getElementById('countTruk');
  if (countTruk) countTruk.innerText = cam.truk.toLocaleString('id-ID');

  const streamBadge = document.getElementById('apiStreamUrlDisplay');
  if (streamBadge) streamBadge.innerText = cam.stream_url;

  const statusEl = document.getElementById('cctvDensityStatus');
  if (statusEl) {
    statusEl.innerText = cam.density || 'Lancar';
    if (cam.density === 'Lancar') {
      statusEl.className = 'font-extrabold text-emerald-400 font-mono';
    } else if (cam.density.includes('Ramai')) {
      statusEl.className = 'font-extrabold text-amber-400 font-mono';
    } else {
      statusEl.className = 'font-extrabold text-rose-400 font-mono';
    }
  }

  if (startStream) {
    playStreamFromApi(`/api/v1/cctv/${activeCctvIndex}/stream`);
  }

  // Polling data telemetri real-time jika studio sedang terbuka
  pollLiveCctvTelemetry(activeCctvIndex);

  renderCameraMarkers();
  drawPredictionChart();
}

let cctvTelemetryInterval = null;

// Telemetri real-time YOLO11 & Random Forest dari backend
async function pollLiveCctvTelemetry(camId) {
  try {
    const res = await fetch(`/api/v1/cctv/${camId}`);
    if (!res.ok) return;
    const json = await res.json();
    if (json.status !== 'success' || !json.data) return;
    const d = json.data;

    const countMobil = document.getElementById('countMobil');
    if (countMobil && d.vehicles) countMobil.innerText = d.vehicles.mobil.toLocaleString('id-ID');
    const countMotor = document.getElementById('countMotor');
    if (countMotor && d.vehicles) countMotor.innerText = d.vehicles.motor.toLocaleString('id-ID');
    const countBus = document.getElementById('countBus');
    if (countBus && d.vehicles) countBus.innerText = d.vehicles.bus.toLocaleString('id-ID');
    const countTruk = document.getElementById('countTruk');
    if (countTruk && d.vehicles) countTruk.innerText = d.vehicles.truk.toLocaleString('id-ID');

    const avgSpeed = document.getElementById('avgSpeed');
    if (avgSpeed) avgSpeed.innerText = `${d.average_speed_kmh} km/jam`;

    const statusEl = document.getElementById('cctvDensityStatus');
    if (statusEl) {
      statusEl.innerText = d.congestion_status || 'Lancar';
      if (d.congestion_status === 'Lancar') {
        statusEl.className = 'font-extrabold text-emerald-400 font-mono';
      } else if (d.congestion_status.includes('Ramai')) {
        statusEl.className = 'font-extrabold text-amber-400 font-mono';
      } else {
        statusEl.className = 'font-extrabold text-rose-400 font-mono';
      }
    }

    if (d.prediction_15m) {
      const pBadge = document.getElementById('predictionBadge');
      if (pBadge) {
        pBadge.innerText = d.prediction_15m.status;
        if (d.prediction_15m.status === 'Aman') {
          pBadge.className = 'text-[9px] font-bold px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-400 border border-emerald-500/30';
        } else if (d.prediction_15m.status === 'Waspada') {
          pBadge.className = 'text-[9px] font-bold px-2 py-0.5 rounded-full bg-amber-500/20 text-amber-400 border border-amber-500/30';
        } else {
          pBadge.className = 'text-[9px] font-bold px-2 py-0.5 rounded-full bg-rose-500/20 text-rose-400 border border-rose-500/30';
        }
      }
      const pPct = document.getElementById('predictionPercentage');
      if (pPct) {
        const riskLabel = d.prediction_15m.risk_percentage < 25 ? 'Rendah' : (d.prediction_15m.risk_percentage < 55 ? 'Sedang' : 'Tinggi');
        pPct.innerText = `${riskLabel} (≈ ${d.prediction_15m.risk_percentage}%)`;
      }
    }

    if (d.lanes) {
      const sLeftStatus = document.getElementById('studioLaneLeftStatus');
      const sLeftSpeed = document.getElementById('studioLaneLeftSpeed');
      const sLeftDot = document.getElementById('studioLaneLeftDot');
      const sRightStatus = document.getElementById('studioLaneRightStatus');
      const sRightSpeed = document.getElementById('studioLaneRightSpeed');
      const sRightDot = document.getElementById('studioLaneRightDot');
      const sBottleneckBadge = document.getElementById('studioLaneBottleneckBadge');

      if (sLeftStatus && d.lanes.left) {
        sLeftStatus.innerText = d.lanes.left.status || 'Lancar';
        sLeftStatus.className = `text-[11px] font-bold ${d.lanes.left.color === 'red' ? 'text-rose-400' : (d.lanes.left.color === 'amber' ? 'text-amber-400' : 'text-emerald-400')}`;
      }
      if (sLeftSpeed && d.lanes.left) sLeftSpeed.innerText = `${d.lanes.left.speed_kmh} km/j`;
      if (sLeftDot && d.lanes.left) {
        sLeftDot.className = `w-2 h-2 rounded-full ${d.lanes.left.color === 'red' ? 'bg-rose-500 animate-pulse' : (d.lanes.left.color === 'amber' ? 'bg-amber-400' : 'bg-emerald-400')}`;
      }

      if (sRightStatus && d.lanes.right) {
        sRightStatus.innerText = d.lanes.right.status || 'Lancar';
        sRightStatus.className = `text-[11px] font-bold ${d.lanes.right.color === 'red' ? 'text-rose-400' : (d.lanes.right.color === 'amber' ? 'text-amber-400' : 'text-emerald-400')}`;
      }
      if (sRightSpeed && d.lanes.right) sRightSpeed.innerText = `${d.lanes.right.speed_kmh} km/j`;
      if (sRightDot && d.lanes.right) {
        sRightDot.className = `w-2 h-2 rounded-full ${d.lanes.right.color === 'red' ? 'bg-rose-500 animate-pulse' : (d.lanes.right.color === 'amber' ? 'bg-amber-400' : 'bg-emerald-400')}`;
      }

      if (sBottleneckBadge) {
        if (d.lanes.is_asymmetric && (d.lanes.left?.status?.includes('Padat') || d.lanes.right?.status?.includes('Padat'))) {
          sBottleneckBadge.classList.remove('hidden');
          const jammedSide = d.lanes.left?.status?.includes('Padat') ? 'Kiri Antrean' : 'Kanan Antrean';
          sBottleneckBadge.innerText = `Asimetris (${jammedSide})`;
        } else {
          sBottleneckBadge.classList.add('hidden');
        }
      }
    }
  } catch (e) {
    console.debug('Telemetry poll error:', e);
  }
}

let quickHlsPlayer = null;
let quickTelemetryInterval = null;
let isAiBoxEnabled = true;

function toggleAiBox() {
  isAiBoxEnabled = !isAiBoxEnabled;
  const overlayText = document.getElementById('aiOverlayText');
  if (overlayText) overlayText.innerText = isAiBoxEnabled ? 'Kotak Deteksi' : 'Siaran Asli';

  const cam = CCTV_CAMERAS.find(c => c.id === activeCctvIndex);
  if (!cam) return;

  if (isAiBoxEnabled) {
    playQuickStream(`/api/v1/cctv/${activeCctvIndex}/stream`, activeCctvIndex);
  } else {
    const hasStream = cam.live_stream && !cam.live_stream.startsWith('https://bpjt.pu.go.id/') && cam.live_stream.length > 5;
    playQuickStream(hasStream ? cam.live_stream : `/api/v1/cctv/${activeCctvIndex}/stream`, activeCctvIndex);
  }
}

function stopQuickStream() {
  if (quickTelemetryInterval) {
    clearInterval(quickTelemetryInterval);
    quickTelemetryInterval = null;
  }
  const streamImg = document.getElementById('quickCctvStreamImg');
  const videoEl = document.getElementById('quickCctvVideo');
  const iframeEl = document.getElementById('quickCctvIframe');
  const placeholder = document.getElementById('quickCctvPlaceholder');

  if (streamImg) {
    // Putus koneksi HTTP multipart secara tuntas agar backend langsung stop proses video & hemat CPU
    streamImg.src = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
    streamImg.removeAttribute('src');
    streamImg.classList.add('hidden');
  }
  if (videoEl) { videoEl.pause(); videoEl.src = ''; videoEl.classList.add('hidden'); }
  if (iframeEl) { iframeEl.src = 'about:blank'; iframeEl.classList.add('hidden'); }
  if (placeholder) placeholder.classList.remove('hidden');
  if (quickHlsPlayer) { quickHlsPlayer.destroy(); quickHlsPlayer = null; }
}

function playQuickStream(streamUrl, camId) {
  stopQuickStream();
  const streamImg = document.getElementById('quickCctvStreamImg');
  const videoEl = document.getElementById('quickCctvVideo');
  const iframeEl = document.getElementById('quickCctvIframe');
  const placeholder = document.getElementById('quickCctvPlaceholder');

  const hideAllQuick = () => {
    if (streamImg) { streamImg.classList.add('hidden'); streamImg.src = ''; }
    if (videoEl) { videoEl.classList.add('hidden'); videoEl.src = ''; }
    if (iframeEl) { iframeEl.classList.add('hidden'); iframeEl.src = 'about:blank'; }
    if (placeholder) placeholder.classList.add('hidden');
  };

  // 1. MJPEG backend stream (Tampilkan live stream dengan transisi mulus)
  if (streamUrl.includes('/api/v1/cctv') && streamUrl.includes('/stream')) {
    hideAllQuick();
    if (placeholder) placeholder.classList.remove('hidden');
    if (streamImg) {
      streamImg.onload = () => {
        if (placeholder) placeholder.classList.add('hidden');
        streamImg.classList.remove('hidden');
      };
      streamImg.onerror = () => {
        // Jika stream backend terkendala, otomatis fallback ke stream langsung HLS
        const cam = CCTV_CAMERAS.find(c => c.id === camId);
        if (cam && cam.live_stream && cam.live_stream.includes('.m3u8')) {
          playQuickStream(cam.live_stream, camId);
        }
      };
      streamImg.src = streamUrl;
    }
    return;
  }

  // 2. HLS .m3u8 stream
  if (streamUrl.includes('.m3u8')) {
    hideAllQuick();
    if (videoEl) {
      videoEl.classList.remove('hidden');
      if (window.Hls && Hls.isSupported()) {
        quickHlsPlayer = new Hls({
          enableWorker: true,
          manifestLoadingTimeOut: 6000,
          manifestLoadingMaxRetry: 1
        });
        quickHlsPlayer.loadSource(streamUrl);
        quickHlsPlayer.attachMedia(videoEl);
        quickHlsPlayer.on(Hls.Events.MANIFEST_PARSED, () => videoEl.play().catch(() => {}));
        quickHlsPlayer.on(Hls.Events.ERROR, (_, data) => {
          if (data.fatal) {
            if (!streamUrl.includes('/api/v1/proxy-stream')) {
              const proxyUrl = `/api/v1/proxy-stream?url=${encodeURIComponent(streamUrl)}`;
              quickHlsPlayer.loadSource(proxyUrl);
              quickHlsPlayer.attachMedia(videoEl);
            } else {
              hideAllQuick();
              if (streamImg) {
                streamImg.classList.remove('hidden');
                streamImg.src = `/api/v1/cctv/${camId}/stream`;
              }
            }
          }
        });
      } else if (videoEl.canPlayType('application/vnd.apple.mpegurl')) {
        videoEl.src = streamUrl;
        videoEl.play().catch(() => {});
      } else {
        hideAllQuick();
        if (streamImg) {
          streamImg.classList.remove('hidden');
          streamImg.src = `/api/v1/cctv/${camId}/stream`;
        }
      }
    }
    return;
  }

  // Fallback MJPEG
  hideAllQuick();
  if (streamImg) {
    streamImg.classList.remove('hidden');
    streamImg.src = `/api/v1/cctv/${camId}/stream`;
  }
}

// Polling live telemetri YOLO untuk quick card
async function updateQuickCctvTelemetry(camId) {
  try {
    const res = await fetch(`/api/v1/cctv/${camId}`);
    if (!res.ok) return;
    const json = await res.json();
    if (json.status !== 'success' || !json.data) return;
    const d = json.data;

    // Simpan ke memori kamera agar instan saat dibuka kembali
    const cam = CCTV_CAMERAS.find(c => c.id === camId);
    if (cam) {
      if (d.vehicles) {
        cam.live_vehicles = d.vehicles;
        cam.mobil = d.vehicles.mobil;
        cam.motor = d.vehicles.motor;
        cam.bus = d.vehicles.bus;
        cam.truk = d.vehicles.truk;
      }
      cam.avgSpeed = d.average_speed_kmh;
      cam.density = d.congestion_status;
    }

    const countMobil = document.getElementById('quickCountMobil');
    if (countMobil && d.vehicles) countMobil.innerText = d.vehicles.mobil.toLocaleString('id-ID');
    const countMotor = document.getElementById('quickCountMotor');
    if (countMotor && d.vehicles) countMotor.innerText = d.vehicles.motor.toLocaleString('id-ID');
    const countBus = document.getElementById('quickCountBus');
    if (countBus && d.vehicles) countBus.innerText = d.vehicles.bus.toLocaleString('id-ID');
    const countTruk = document.getElementById('quickCountTruk');
    if (countTruk && d.vehicles) countTruk.innerText = d.vehicles.truk.toLocaleString('id-ID');

    const quickSpeed = document.getElementById('quickCamSpeed');
    if (quickSpeed) quickSpeed.innerText = `${d.average_speed_kmh} km/j`;

    const quickDensity = document.getElementById('quickDensityBadge');
    if (quickDensity) {
      quickDensity.innerText = d.congestion_status || 'Lancar';
      if (d.congestion_status === 'Lancar') {
        quickDensity.className = 'text-xs font-black text-emerald-400 font-mono';
      } else if (d.congestion_status && d.congestion_status.includes('Ramai')) {
        quickDensity.className = 'text-xs font-black text-amber-400 font-mono';
      } else {
        quickDensity.className = 'text-xs font-black text-rose-400 font-mono';
      }
    }

    const timerBadge = document.getElementById('quickTimerBadge');
    if (timerBadge) {
      const now = new Date();
      timerBadge.innerText = `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}:${String(now.getSeconds()).padStart(2, '0')} WIB`;
    }

    if (d.lanes) {
      cam.lanes = d.lanes;
      const leftStatus = document.getElementById('laneLeftStatus');
      const leftSpeed = document.getElementById('laneLeftSpeed');
      const leftDot = document.getElementById('laneLeftDot');
      const rightStatus = document.getElementById('laneRightStatus');
      const rightSpeed = document.getElementById('laneRightSpeed');
      const rightDot = document.getElementById('laneRightDot');
      const bottleneckBadge = document.getElementById('quickLaneBottleneckBadge');

      if (leftStatus && d.lanes.left) {
        leftStatus.innerText = d.lanes.left.status || 'Lancar';
        leftStatus.className = `text-[11px] font-bold ${d.lanes.left.color === 'red' ? 'text-rose-400' : (d.lanes.left.color === 'amber' ? 'text-amber-400' : 'text-emerald-400')}`;
      }
      if (leftSpeed && d.lanes.left) leftSpeed.innerText = `${d.lanes.left.speed_kmh} km/j`;
      if (leftDot && d.lanes.left) {
        leftDot.className = `w-2 h-2 rounded-full ${d.lanes.left.color === 'red' ? 'bg-rose-500 animate-pulse' : (d.lanes.left.color === 'amber' ? 'bg-amber-400' : 'bg-emerald-400')}`;
      }

      if (rightStatus && d.lanes.right) {
        rightStatus.innerText = d.lanes.right.status || 'Lancar';
        rightStatus.className = `text-[11px] font-bold ${d.lanes.right.color === 'red' ? 'text-rose-400' : (d.lanes.right.color === 'amber' ? 'text-amber-400' : 'text-emerald-400')}`;
      }
      if (rightSpeed && d.lanes.right) rightSpeed.innerText = `${d.lanes.right.speed_kmh} km/j`;
      if (rightDot && d.lanes.right) {
        rightDot.className = `w-2 h-2 rounded-full ${d.lanes.right.color === 'red' ? 'bg-rose-500 animate-pulse' : (d.lanes.right.color === 'amber' ? 'bg-amber-400' : 'bg-emerald-400')}`;
      }

      if (bottleneckBadge) {
        if (d.lanes.is_asymmetric && (d.lanes.left?.status?.includes('Padat') || d.lanes.right?.status?.includes('Padat'))) {
          bottleneckBadge.classList.remove('hidden');
          const jammedSide = d.lanes.left?.status?.includes('Padat') ? 'Kiri Antrean' : 'Kanan Antrean';
          bottleneckBadge.innerText = `Asimetris (${jammedSide})`;
        } else {
          bottleneckBadge.classList.add('hidden');
        }
      }
    }
  } catch (e) {
    console.debug('Quick card telemetry error:', e);
  }
}

// Map-First CCTV Quick Info Card (Langsung putar live stream & deteksi instan saat marker diklik)
function showQuickCctvCard(camId) {
  activeCctvIndex = parseInt(camId, 10);
  const cam = CCTV_CAMERAS.find(c => c.id === activeCctvIndex) || CCTV_CAMERAS[0];
  if (!cam) return;

  const quickCard = document.getElementById('cctvQuickCard');
  if (!quickCard) return;

  const quickName = document.getElementById('quickCamName');
  if (quickName) quickName.innerText = cam.name;
  const quickAgency = document.getElementById('quickCamAgency');
  if (quickAgency) quickAgency.innerText = `${cam.region} · ${cam.agency}`;
  const quickSpeed = document.getElementById('quickCamSpeed');
  if (quickSpeed) quickSpeed.innerText = `${cam.avgSpeed} km/j`;

  const quickDensity = document.getElementById('quickDensityBadge');
  if (quickDensity) {
    quickDensity.innerText = cam.density || 'Lancar';
    quickDensity.className = `text-xs font-black font-mono ${cam.densityColor === 'red' ? 'text-rose-400' : (cam.densityColor === 'orange' || cam.densityColor === 'amber' ? 'text-amber-400' : 'text-emerald-400')}`;
  }

  // Tampilkan data per-jalur awal
  const leftStatus = document.getElementById('laneLeftStatus');
  const leftSpeed = document.getElementById('laneLeftSpeed');
  const leftDot = document.getElementById('laneLeftDot');
  const rightStatus = document.getElementById('laneRightStatus');
  const rightSpeed = document.getElementById('laneRightSpeed');
  const rightDot = document.getElementById('laneRightDot');
  const bottleneckBadge = document.getElementById('quickLaneBottleneckBadge');

  if (cam.lanes) {
    if (leftStatus && cam.lanes.left) {
      leftStatus.innerText = cam.lanes.left.status || 'Lancar';
      leftStatus.className = `text-[11px] font-bold ${cam.lanes.left.color === 'red' ? 'text-rose-400' : (cam.lanes.left.color === 'amber' ? 'text-amber-400' : 'text-emerald-400')}`;
    }
    if (leftSpeed && cam.lanes.left) leftSpeed.innerText = `${cam.lanes.left.speed_kmh} km/j`;
    if (leftDot && cam.lanes.left) {
      leftDot.className = `w-2 h-2 rounded-full ${cam.lanes.left.color === 'red' ? 'bg-rose-500 animate-pulse' : (cam.lanes.left.color === 'amber' ? 'bg-amber-400' : 'bg-emerald-400')}`;
    }
    if (rightStatus && cam.lanes.right) {
      rightStatus.innerText = cam.lanes.right.status || 'Lancar';
      rightStatus.className = `text-[11px] font-bold ${cam.lanes.right.color === 'red' ? 'text-rose-400' : (cam.lanes.right.color === 'amber' ? 'text-amber-400' : 'text-emerald-400')}`;
    }
    if (rightSpeed && cam.lanes.right) rightSpeed.innerText = `${cam.lanes.right.speed_kmh} km/j`;
    if (rightDot && cam.lanes.right) {
      rightDot.className = `w-2 h-2 rounded-full ${cam.lanes.right.color === 'red' ? 'bg-rose-500 animate-pulse' : (cam.lanes.right.color === 'amber' ? 'bg-amber-400' : 'bg-emerald-400')}`;
    }
    if (bottleneckBadge) {
      if (cam.lanes.is_asymmetric && (cam.lanes.left?.status?.includes('Padat') || cam.lanes.right?.status?.includes('Padat'))) {
        bottleneckBadge.classList.remove('hidden');
        const jammedSide = cam.lanes.left?.status?.includes('Padat') ? 'Kiri Antrean' : 'Kanan Antrean';
        bottleneckBadge.innerText = `Asimetris (${jammedSide})`;
      } else {
        bottleneckBadge.classList.add('hidden');
      }
    }
  } else {
    if (leftStatus) { leftStatus.innerText = 'Lancar'; leftStatus.className = 'text-[11px] font-bold text-emerald-400'; }
    if (leftSpeed) leftSpeed.innerText = '46 km/j';
    if (leftDot) leftDot.className = 'w-2 h-2 rounded-full bg-emerald-400';
    if (rightStatus) { rightStatus.innerText = 'Lancar'; rightStatus.className = 'text-[11px] font-bold text-emerald-400'; }
    if (rightSpeed) rightSpeed.innerText = '48 km/j';
    if (rightDot) rightDot.className = 'w-2 h-2 rounded-full bg-emerald-400';
    if (bottleneckBadge) bottleneckBadge.classList.add('hidden');
  }

  // Tampilkan data deteksi kendaraan aktual (atau indikator memindai AI)
  const countMobil = document.getElementById('quickCountMobil');
  if (countMobil) countMobil.innerText = (cam.live_vehicles ? cam.live_vehicles.mobil : '...');
  const countMotor = document.getElementById('quickCountMotor');
  if (countMotor) countMotor.innerText = (cam.live_vehicles ? cam.live_vehicles.motor : '...');
  const countBus = document.getElementById('quickCountBus');
  if (countBus) countBus.innerText = (cam.live_vehicles ? cam.live_vehicles.bus : '...');
  const countTruk = document.getElementById('quickCountTruk');
  if (countTruk) countTruk.innerText = (cam.live_vehicles ? cam.live_vehicles.truk : '...');

  quickCard.classList.remove('hidden');
  if (window.lucide) lucide.createIcons();

  // LANGSUNG PUTAR STREAM DENGAN KOTAK DETEKSI YOLO AI (Atau Raw HD sesuai toggle)
  if (isAiBoxEnabled) {
    playQuickStream(`/api/v1/cctv/${activeCctvIndex}/stream`, activeCctvIndex);
  } else {
    const hasStream = cam.live_stream && !cam.live_stream.startsWith('https://bpjt.pu.go.id/') && cam.live_stream.length > 5;
    playQuickStream(hasStream ? cam.live_stream : `/api/v1/cctv/${activeCctvIndex}/stream`, activeCctvIndex);
  }

  // Jalankan deteksi real-time instan dan polling setiap 4 detik (hemat CPU & bandwidth)
  updateQuickCctvTelemetry(activeCctvIndex);
  if (quickTelemetryInterval) clearInterval(quickTelemetryInterval);
  quickTelemetryInterval = setInterval(() => {
    if (!document.hidden) updateQuickCctvTelemetry(activeCctvIndex);
  }, 4000);

  // Highlight marker & pan halus ke kamera
  renderCameraMarkers();
  map.panTo(cam.coords, { animate: true, duration: 0.6 });
}

function closeQuickCctvCard() {
  const quickCard = document.getElementById('cctvQuickCard');
  if (quickCard) quickCard.classList.add('hidden');
  stopQuickStream();
}

// Inisialisasi Fitur Drag & Drop Bebas untuk Kotak Preview CCTV (Bisa digeser ke mana saja)
function initDraggableQuickCard() {
  const card = document.getElementById('cctvQuickCard');
  const header = document.getElementById('cctvQuickCardHeader');
  if (!card || !header) return;

  let isDragging = false;
  let startMouseX = 0;
  let startMouseY = 0;
  let startCardLeft = 0;
  let startCardTop = 0;

  function startDrag(clientX, clientY) {
    isDragging = true;
    startMouseX = clientX;
    startMouseY = clientY;

    const rect = card.getBoundingClientRect();
    startCardLeft = rect.left;
    startCardTop = rect.top;

    // Pastikan posisi inline eksplisit dalam pixel dan matikan transform Tailwind
    card.style.position = 'fixed';
    card.style.bottom = 'auto';
    card.style.right = 'auto';
    card.style.left = startCardLeft + 'px';
    card.style.top = startCardTop + 'px';
    card.style.transform = 'none';
    card.style.transition = 'none';
    card.classList.add('ring-2', 'ring-indigo-500', 'shadow-2xl');
    document.body.style.userSelect = 'none';
  }

  function moveDrag(clientX, clientY) {
    if (!isDragging) return;
    const deltaX = clientX - startMouseX;
    const deltaY = clientY - startMouseY;

    let newLeft = startCardLeft + deltaX;
    let newTop = startCardTop + deltaY;

    const maxLeft = Math.max(10, window.innerWidth - card.offsetWidth - 10);
    const maxTop = Math.max(10, window.innerHeight - card.offsetHeight - 10);

    newLeft = Math.max(10, Math.min(newLeft, maxLeft));
    newTop = Math.max(10, Math.min(newTop, maxTop));

    card.style.left = newLeft + 'px';
    card.style.top = newTop + 'px';
  }

  function endDrag() {
    if (!isDragging) return;
    isDragging = false;
    card.style.transition = '';
    card.classList.remove('ring-2', 'ring-indigo-500', 'shadow-2xl');
    document.body.style.userSelect = '';
  }

  // Mouse Drag: Pasang event listener ke window agar saat digeser kencang kursor tidak lepas
  header.addEventListener('mousedown', (e) => {
    if (e.target.closest('button')) return;
    e.preventDefault();
    startDrag(e.clientX, e.clientY);

    const onMouseMove = (ev) => {
      ev.preventDefault();
      moveDrag(ev.clientX, ev.clientY);
    };

    const onMouseUp = () => {
      endDrag();
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
    };

    window.addEventListener('mousemove', onMouseMove, { passive: false });
    window.addEventListener('mouseup', onMouseUp);
  });

  // Touch Drag: Untuk Touchpad, Tablet, atau Layar Sentuh
  header.addEventListener('touchstart', (e) => {
    if (e.target.closest('button')) return;
    const touch = e.touches[0];
    startDrag(touch.clientX, touch.clientY);

    const onTouchMove = (ev) => {
      if (ev.touches && ev.touches[0]) {
        moveDrag(ev.touches[0].clientX, ev.touches[0].clientY);
      }
    };

    const onTouchEnd = () => {
      endDrag();
      window.removeEventListener('touchmove', onTouchMove);
      window.removeEventListener('touchend', onTouchEnd);
    };

    window.addEventListener('touchmove', onTouchMove, { passive: true });
    window.addEventListener('touchend', onTouchEnd);
  }, { passive: true });
}

// Buka CCTV Vision & AI Studio Drawer (Opsional jika user klik buka analisis lengkap)
function openCctvStudio() {
  closeQuickCctvCard();

  const drawer = document.getElementById('cctvStudioDrawer');
  if (drawer) drawer.classList.remove('translate-x-full');

  changeCCTV(activeCctvIndex, true);
  if (window.lucide) lucide.createIcons();

  if (cctvTelemetryInterval) clearInterval(cctvTelemetryInterval);
  cctvTelemetryInterval = setInterval(() => {
    pollLiveCctvTelemetry(activeCctvIndex);
  }, 2000);
}

// Tutup CCTV Studio Drawer & hentikan pemutaran stream
function closeCctvStudio() {
  const drawer = document.getElementById('cctvStudioDrawer');
  if (drawer) drawer.classList.add('translate-x-full');

  if (cctvTelemetryInterval) {
    clearInterval(cctvTelemetryInterval);
    cctvTelemetryInterval = null;
  }

  // Hentikan video untuk efisiensi browser & CPU
  const streamImg = document.getElementById('cctvStreamImg');
  const videoEl = document.getElementById('cctvVideo');
  const iframeEl = document.getElementById('cctvIframe');
  if (streamImg) streamImg.src = '';
  if (videoEl) { videoEl.pause(); videoEl.src = ''; }
  if (iframeEl) iframeEl.src = 'about:blank';
  if (hlsPlayer) { hlsPlayer.destroy(); hlsPlayer = null; }
}

// 4. PREDICTION CHARTS
function initSparklineCharts() {
  drawPredictionChart();
  drawTrafficTrendSparkline();
}

function drawPredictionChart() {
  const canvas = document.getElementById('predictionChart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();

  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  ctx.scale(dpr, dpr);

  const w = rect.width;
  const h = rect.height;

  ctx.clearRect(0, 0, w, h);

  let points;
  let strokeColor, fillColor;

  if (isJamSimulated) {
    points = [
      { x: 0, y: h * 0.75 },
      { x: w * 0.35, y: h * 0.55 },
      { x: w * 0.70, y: h * 0.25 },
      { x: w, y: h * 0.15 }
    ];
    strokeColor = '#ef4444';
    fillColor = 'rgba(239, 68, 68, 0.15)';
  } else if (activeRouteIndex === 1) {
    points = [
      { x: 0, y: h * 0.65 },
      { x: w * 0.35, y: h * 0.50 },
      { x: w * 0.70, y: h * 0.45 },
      { x: w, y: h * 0.40 }
    ];
    strokeColor = '#f59e0b';
    fillColor = 'rgba(245, 158, 11, 0.15)';
  } else if (activeRouteIndex === 2) {
    points = [
      { x: 0, y: h * 0.60 },
      { x: w * 0.35, y: h * 0.60 },
      { x: w * 0.70, y: h * 0.55 },
      { x: w, y: h * 0.55 }
    ];
    strokeColor = '#38bdf8';
    fillColor = 'rgba(56, 189, 248, 0.15)';
  } else {
    points = [
      { x: 0, y: h * 0.85 },
      { x: w * 0.35, y: h * 0.75 },
      { x: w * 0.70, y: h * 0.80 },
      { x: w, y: h * 0.70 }
    ];
    strokeColor = '#10b981';
    fillColor = 'rgba(16, 185, 129, 0.15)';
  }

  ctx.beginPath();
  ctx.moveTo(points[0].x, h);
  ctx.lineTo(points[0].x, points[0].y);
  for (let i = 0; i < points.length - 1; i++) {
    const xc = (points[i].x + points[i + 1].x) / 2;
    const yc = (points[i].y + points[i + 1].y) / 2;
    ctx.quadraticCurveTo(points[i].x, points[i].y, xc, yc);
  }
  ctx.lineTo(points[points.length - 1].x, points[points.length - 1].y);
  ctx.lineTo(w, h);
  ctx.closePath();
  ctx.fillStyle = fillColor;
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 0; i < points.length - 1; i++) {
    const xc = (points[i].x + points[i + 1].x) / 2;
    const yc = (points[i].y + points[i + 1].y) / 2;
    ctx.quadraticCurveTo(points[i].x, points[i].y, xc, yc);
  }
  ctx.lineTo(points[points.length - 1].x, points[points.length - 1].y);
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 2.5;
  ctx.stroke();

  points.slice(1).forEach(pt => {
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = strokeColor;
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  });
}

function drawTrafficTrendSparkline() {
  const canvas = document.getElementById('trafficTrendSparkline');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();

  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  ctx.scale(dpr, dpr);

  const w = rect.width;
  const h = rect.height;

  const rawData = [18, 22, 25, 30, 45, 50, 42, 58, 62, 55, 68, 70];
  const step = w / (rawData.length - 1);

  ctx.clearRect(0, 0, w, h);

  ctx.beginPath();
  rawData.forEach((val, i) => {
    const x = i * step;
    const y = h - (val / 100) * (h - 6) - 3;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });

  ctx.strokeStyle = '#f59e0b';
  ctx.lineWidth = 2;
  ctx.stroke();
}

// 5. SIMULATION LOGIC FOR PPU
async function toggleSimulatedJam() {
  isJamSimulated = !isJamSimulated;
  const btnText = document.getElementById('btnTriggerJamText');

  // Trigger Backend Simulation API
  try {
    await fetch('/api/v1/cctv/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ cctv_id: activeCctvIndex, jam: isJamSimulated })
    });
  } catch (err) {}

  if (isJamSimulated) {
    btnText.innerText = "Pulihkan Kondisi Lancar";

    ROUTE_DATA[0].condition = "Padat Merayap Cawang - Becakayu";
    ROUTE_DATA[0].time = "38 min";
    ROUTE_DATA[0].risk = "Tinggi (≈ 85%)";
    ROUTE_DATA[0].riskBadge = "Antrean Panjang";
    ROUTE_DATA[0].recommendationTitle = "Peringatan Antrean: Alihkan Rute Segera!";
    ROUTE_DATA[0].recommendationDesc = "CCTV Pelabuhan mendeteksi lonjakan antrean feri di Simpang Becakayu & Kalimalang. Alihkan rute ke Jalur Kalimalang.";

    document.getElementById('route0StatusText').innerText = "Macet Parah (38 min)";
    document.getElementById('route0StatusText').parentElement.className = "flex items-center space-x-1 text-red-400 text-[11px] font-bold";

    selectRoute(activeRouteIndex);
    showNotification("⚠️ TrafficMind PPU Alert: Kepadatan Tol Becakayu!", "Terjadi perlambatan ke 8 km/jam. Disarankan beralih ke Rute Alternatif Kalimalang.");
  } else {
    btnText.innerText = "Simulasi Macet Tol Becakayu";

    ROUTE_DATA[0].condition = "Lancar";
    ROUTE_DATA[0].time = "24 min";
    ROUTE_DATA[0].risk = "Rendah (≈ 15%)";
    ROUTE_DATA[0].riskBadge = "Aman";
    ROUTE_DATA[0].recommendationTitle = "Rute utama beraspal mulus & terpantau CCTV.";
    ROUTE_DATA[0].recommendationDesc = "Jalur arteri terpendek dengan kondisi lancar dan sensor kamera aktif di Simpang Silkar & Nipah-Nipah.";

    document.getElementById('route0StatusText').innerText = "Lancar";
    document.getElementById('route0StatusText').parentElement.className = "flex items-center space-x-1 text-emerald-400 text-[11px] font-semibold";

    selectRoute(0);
    showNotification("✅ Lalu Lintas Jakarta - Bekasi Normal", "Rute Utama kembali lancar dengan estimasi 24 menit.");
  }
}

function applySmartReroute() {
  if (isJamSimulated) {
    selectRoute(1);
    showNotification("🔄 Berhasil Re-Route", "Rute dialihkan ke Kalimalang Arteri - Menghemat 10 menit!");
  } else {
    selectRoute(0);
    showNotification("⚡ Rute Optimal", "Rute Utama Tol Becakayu adalah pilihan tercepat saat ini.");
  }
}

function showNotification(title, message) {
  let toast = document.getElementById('trafficToast');
  if (!toast) {
    toast = document.createElement('div');
    toast.id = 'trafficToast';
    toast.onclick = () => {
      toast.classList.remove('translate-y-0', 'opacity-100');
      toast.classList.add('translate-y-8', 'opacity-0', 'pointer-events-none');
    };
    document.body.appendChild(toast);
  }

  // Posisi di tengah bawah (bottom center) agar tidak pernah menutupi tombol navigasi di kanan bawah
  toast.className = 'fixed bottom-7 left-1/2 -translate-x-1/2 z-40 max-w-md bg-surface-900/95 border border-indigo-500/70 rounded-2xl px-4 py-2.5 shadow-2xl backdrop-blur-xl transition-all duration-300 transform translate-y-8 opacity-0 cursor-pointer pointer-events-auto select-none';

  toast.innerHTML = `
    <div class="flex items-center space-x-3">
      <div class="w-7 h-7 rounded-xl bg-indigo-600/25 border border-indigo-500/40 flex items-center justify-center text-indigo-400 shrink-0">
        <svg class="w-3.5 h-3.5 fill-current" viewBox="0 0 24 24"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 15h-2v-2h2v2zm0-4h-2V7h2v6z"/></svg>
      </div>
      <div class="min-w-0 pr-1">
        <h4 class="text-xs font-bold text-white truncate">${title}</h4>
        <p class="text-[11px] text-slate-300 leading-tight">${message}</p>
      </div>
    </div>
  `;

  setTimeout(() => {
    toast.classList.remove('translate-y-8', 'opacity-0', 'pointer-events-none');
    toast.classList.add('translate-y-0', 'opacity-100');
  }, 30);

  if (toast._timer) clearTimeout(toast._timer);
  toast._timer = setTimeout(() => {
    toast.classList.remove('translate-y-0', 'opacity-100');
    toast.classList.add('translate-y-8', 'opacity-0', 'pointer-events-none');
  }, 2500);
}

// 6. REAL-TIME CLOCK (WITA) & EVENT LISTENERS
function startLiveClock() {
  const clockEl = document.getElementById('navLiveClock');
  const cctvTimerEl = document.getElementById('cctvTimer');
  const t1 = document.getElementById('timeStep1');
  const t2 = document.getElementById('timeStep2');
  const t3 = document.getElementById('timeStep3');

  function update() {
    const now = new Date();
    const utc = now.getTime() + (now.getTimezoneOffset() * 60000);
    const wib = new Date(utc + (3600000 * 7));

    const h = String(wib.getHours()).padStart(2, '0');
    const m = String(wib.getMinutes()).padStart(2, '0');
    const s = String(wib.getSeconds()).padStart(2, '0');

    if (clockEl) clockEl.innerText = `${h}:${m} WIB`;
    if (cctvTimerEl) cctvTimerEl.innerText = `${h}:${m}:${s}`;

    if (t1 && t2 && t3) {
      const p1 = new Date(wib.getTime() + 5 * 60000);
      const p2 = new Date(wib.getTime() + 10 * 60000);
      const p3 = new Date(wib.getTime() + 15 * 60000);

      t1.innerText = `${String(p1.getHours()).padStart(2, '0')}:${String(p1.getMinutes()).padStart(2, '0')}`;
      t2.innerText = `${String(p2.getHours()).padStart(2, '0')}:${String(p2.getMinutes()).padStart(2, '0')}`;
      t3.innerText = `${String(p3.getHours()).padStart(2, '0')}:${String(p3.getMinutes()).padStart(2, '0')}`;
    }
  }

  update();
  setInterval(update, 1000);
}

function setupEventListeners() {
  const btnSearchRoute = document.getElementById('btnSearchRoute');
  if (btnSearchRoute) {
    btnSearchRoute.addEventListener('click', () => {
      const destInput = document.getElementById('inputDestination');
      const destVal = destInput ? destInput.value : '';
      recalculateRoutesFromGps();
      showNotification("Rute Cerdas Dihitung", `Memuat rekomendasi rute AI menuju ${destVal}.`);
      
      // Fit map to current route
      if (ROUTE_DATA[activeRouteIndex] && ROUTE_DATA[activeRouteIndex].coords.length > 0) {
        const bounds = L.latLngBounds(ROUTE_DATA[activeRouteIndex].coords);
        map.fitBounds(bounds, { padding: [50, 50], maxZoom: 14 });
      }
    });
  }

  // Tombol My Location (GPS Perangkat)
  const btnMyLoc = document.getElementById('btnMyLocation');
  if (btnMyLoc) {
    btnMyLoc.addEventListener('click', recenterToUserGps);
  }

  // Tombol Live Tracking (Navigasi Real-Time)
  const btnTrack = document.getElementById('btnToggleTracking');
  if (btnTrack) {
    btnTrack.addEventListener('click', toggleLiveTracking);
  }

  // Tombol GPS di input Titik Awal
  const btnGps = document.getElementById('btnGpsOrigin');
  if (btnGps) {
    btnGps.addEventListener('click', () => {
      initGeolocation();
    });
  }

  const btnCompass = document.getElementById('btnCompass');
  if (btnCompass) {
    btnCompass.addEventListener('click', () => {
      if (userLocation) {
        map.flyTo([userLocation.lat, userLocation.lng], 15, { duration: 1.0 });
      } else {
        map.setView([-6.2250, 106.8900], 12);
      }
    });
  }

  const btnTriggerJam = document.getElementById('btnTriggerJam');
  if (btnTriggerJam) {
    btnTriggerJam.addEventListener('click', toggleSimulatedJam);
  }

  // Fullscreen Modal
  const btnFullscreenCctv = document.getElementById('btnFullscreenCctv');
  if (btnFullscreenCctv) {
    btnFullscreenCctv.addEventListener('click', () => {
      const modal = document.getElementById('cctvFullscreenModal');
      const cam = CCTV_CAMERAS.find(c => c.id === activeCctvIndex) || CCTV_CAMERAS[0];
      if (cam && document.getElementById('fsModalTitle')) {
        document.getElementById('fsModalTitle').innerText = `${cam.name} (${cam.agency}) - Live Stream`;
      }
      if (modal) modal.classList.remove('hidden');

      const fsImg = document.getElementById('fsCctvStreamImg');
      if (fsImg) {
        fsImg.src = `/api/v1/cctv/${activeCctvIndex}/stream`;
      }
    });
  }

  // Toggle Map Tiles Panel: Menampilkan Panel Pilihan Lapisan Peta Google Maps
  const btnToggleSatellite = document.getElementById('btnToggleSatellite');
  if (btnToggleSatellite) {
    btnToggleSatellite.addEventListener('click', (e) => {
      e.stopPropagation();
      window.toggleMapLayersPanel();
    });
  }

  // Klik di luar panel layers menutup panel
  document.addEventListener('click', (e) => {
    const layersPanel = document.getElementById('mapLayersPanel');
    const layersBtn = document.getElementById('btnToggleSatellite');
    if (layersPanel && !layersPanel.classList.contains('hidden')) {
      if (!layersPanel.contains(e.target) && !layersBtn.contains(e.target)) {
        layersPanel.classList.add('hidden');
      }
    }
  });

  const btnOpenDocs = document.getElementById('btnOpenDocs');
  if (btnOpenDocs) {
    btnOpenDocs.addEventListener('click', openDocsModal);
  }

  // Map-First Minimalist Sidebar Toggle
  const btnToggleSidebar = document.getElementById('btnToggleSidebar');
  const btnCloseSidebar = document.getElementById('btnCloseSidebar');
  const sidebar = document.getElementById('sidebar');
  const sidebarBackdrop = document.getElementById('sidebarBackdrop');

  if (btnToggleSidebar && sidebar) {
    btnToggleSidebar.addEventListener('click', () => {
      sidebar.classList.remove('-translate-x-full');
      if (sidebarBackdrop) sidebarBackdrop.classList.remove('hidden');
    });
  }
  const closeSidebar = () => {
    if (sidebar) sidebar.classList.add('-translate-x-full');
    if (sidebarBackdrop) sidebarBackdrop.classList.add('hidden');
  };
  if (btnCloseSidebar) btnCloseSidebar.addEventListener('click', closeSidebar);
  if (sidebarBackdrop) sidebarBackdrop.addEventListener('click', closeSidebar);

  // Map-First CCTV Quick Card
  const btnCloseQuick = document.getElementById('btnCloseQuickCard');
  if (btnCloseQuick) {
    btnCloseQuick.addEventListener('click', closeQuickCctvCard);
  }
  const btnOpenStudio = document.getElementById('btnOpenCctvStudio');
  if (btnOpenStudio) {
    btnOpenStudio.addEventListener('click', openCctvStudio);
  }
  const btnToggleAi = document.getElementById('btnToggleAiBox');
  if (btnToggleAi) {
    btnToggleAi.addEventListener('click', toggleAiBox);
  }

  // Map-First CCTV Studio Drawer
  const btnCloseStudio = document.getElementById('btnCloseCctvStudio');
  if (btnCloseStudio) {
    btnCloseStudio.addEventListener('click', closeCctvStudio);
  }

  // =========================================================================
  // GOOGLE MAPS STYLE SEARCH & AUTOCOMPLETE ENGINE
  // =========================================================================
  const mainSearchInput = document.getElementById('mainSearchInput');
  const btnClearSearch = document.getElementById('btnClearSearch');
  const searchResultsDropdown = document.getElementById('searchResultsDropdown');
  const searchResultsList = document.getElementById('searchResultsList');
  const searchResultCountText = document.getElementById('searchResultCountText');
  const googleSearchBar = document.getElementById('googleSearchBar');
  const googleDirectionsBar = document.getElementById('googleDirectionsBar');
  const quickCategoryChips = document.getElementById('quickCategoryChips');
  const btnOpenDirections = document.getElementById('btnOpenDirections');
  const btnCloseDirections = document.getElementById('btnCloseDirections');
  const placeDetailCard = document.getElementById('placeDetailCard');
  const btnClosePlaceCard = document.getElementById('btnClosePlaceCard');
  const btnPlaceGetDirections = document.getElementById('btnPlaceGetDirections');
  const btnPlaceViewCctv = document.getElementById('btnPlaceViewCctv');
  const routePanel = document.getElementById('routePanel');
  const btnSearch = document.getElementById('btnSearchRoute');
  const inputDest = document.getElementById('inputDestination');
  const inputOrig = document.getElementById('inputOrigin');
  const btnSwap = document.getElementById('btnSwapLocations');
  const btnGpsOrig = document.getElementById('btnGpsOrigin');

  let searchDebounceTimer = null;

  // Fungsi Global: Filter Kategori Cepat (Universitas, RS, Mall, dsb.)
  window.quickFilterCategory = function(catKey) {
    const input = document.getElementById('mainSearchInput');
    const btnClear = document.getElementById('btnClearSearch');
    if (input) {
      input.value = catKey;
      if (btnClear) btnClear.classList.remove('hidden');
      performSearch(catKey);
    }
  };

  // Handler Input Nativ Search Bar
  window.handleSearchInput = function(val) {
    const btnClear = document.getElementById('btnClearSearch');
    if (btnClear) {
      if (val && val.length > 0) btnClear.classList.remove('hidden');
      else btnClear.classList.add('hidden');
    }
    performSearch(val);
  };

  window.handleSearchFocus = function(val) {
    if (val && val.trim().length >= 2) {
      performSearch(val);
    }
  };

  // Autocomplete & Hybrid Search (Curated POI + CCTV Nusantara + Photon Komoot API)
  function performSearch(query) {
    const q = (query || '').trim().toLowerCase();
    const dropdown = document.getElementById('searchResultsDropdown');
    const resultsList = document.getElementById('searchResultsList');
    if (!dropdown || !resultsList) return;

    if (!q || q.length < 2) {
      dropdown.classList.add('hidden');
      return;
    }

    const matches = [];

    // 1. CARI INSTAN DI BASIS DATA TERKURASI POI & UNIVERSITAS
    KNOWN_INDONESIAN_POIS.forEach(poi => {
      const matchName = poi.name.toLowerCase().includes(q);
      const matchCategory = poi.category.toLowerCase().includes(q);
      const matchTags = poi.tags && poi.tags.some(t => t.includes(q));
      const matchAddr = poi.address && poi.address.toLowerCase().includes(q);
      if (matchName || matchCategory || matchTags || matchAddr) {
        const est = getEstimatedDistanceAndTime(poi.lat, poi.lng);
        matches.push({
          name: poi.name,
          category: poi.category,
          address: poi.address,
          icon: poi.icon || '📍',
          lat: poi.lat,
          lng: poi.lng,
          distStr: est.distStr,
          timeStr: est.timeStr,
          distKm: est.distKm,
          source: 'poi'
        });
      }
    });

    // 2. CARI DI KAMERA CCTV AKTIF
    if (CCTV_CAMERAS && CCTV_CAMERAS.length > 0) {
      CCTV_CAMERAS.forEach(cam => {
        if (cam.name.toLowerCase().includes(q) || (cam.region && cam.region.toLowerCase().includes(q)) || (q === 'cctv')) {
          const est = getEstimatedDistanceAndTime(cam.coords[0], cam.coords[1]);
          matches.push({
            name: cam.name,
            category: `Kamera CCTV Live (${cam.agency || 'DISHUB'})`,
            address: cam.region || 'CCTV Nusantara',
            icon: '📹',
            lat: cam.coords[0],
            lng: cam.coords[1],
            distStr: est.distStr,
            timeStr: est.timeStr,
            distKm: est.distKm,
            cctvId: cam.id,
            source: 'cctv'
          });
        }
      });
    }

    // Urutkan berdasarkan jarak terdekat dari pengguna
    matches.sort((a, b) => a.distKm - b.distKm);

    // LANGSUNG RENDER HASIL LOKAL INSTAN DALAM 0 MS (atau status mencari jika belum ada hasil lokal)
    if (matches.length > 0) {
      renderSearchResults(matches.slice(0, 12), q);
    } else {
      dropdown.classList.remove('hidden');
      resultsList.innerHTML = `
        <div class="p-4 text-center text-slate-400 text-xs">
          <p class="font-semibold text-slate-300">Mencari "${query.trim()}" di seluruh peta...</p>
          <p class="text-[11px] text-slate-500 mt-1">Memindai ArcGIS, OpenStreetMap &amp; Photon sesuai lokasi GPS Anda</p>
        </div>
      `;
    }

    // 3. Multi-Engine Search Proxy (/api/v1/search) dengan debounce 280ms & abort otomatis
    const userLat = (userLocation && userLocation.lat) ? userLocation.lat : currentOriginCoords[0];
    const userLng = (userLocation && userLocation.lng) ? userLocation.lng : currentOriginCoords[1];

    if (searchDebounceTimer) clearTimeout(searchDebounceTimer);
    if (window._lintaraSearchAbort) {
      try { window._lintaraSearchAbort.abort(); } catch (_) {}
    }

    searchDebounceTimer = setTimeout(() => {
      const controller = new AbortController();
      window._lintaraSearchAbort = controller;
      const timeoutId = setTimeout(() => controller.abort(), 6500);

      fetch(
        `/api/v1/search?q=${encodeURIComponent(query.trim())}&lat=${userLat}&lng=${userLng}&limit=14`,
        { signal: controller.signal }
      )
        .then(r => r.json())
        .then(sData => {
          clearTimeout(timeoutId);
          if (sData && Array.isArray(sData.results)) {
            sData.results.forEach(item => {
              const lat = Number(item.lat);
              const lng = Number(item.lng);
              if (Number.isNaN(lat) || Number.isNaN(lng)) return;

              // Deduplikasi berdasarkan jarak koordinat (< ~80m) agar cabang berbeda dengan nama sama tetap tampil!
              const alreadyExists = matches.some(
                m => Math.abs(m.lat - lat) < 0.0008 && Math.abs(m.lng - lng) < 0.0008
              );
              if (!alreadyExists) {
                const est = getEstimatedDistanceAndTime(lat, lng);
                let icon = '📍';
                const pType = `${item.category || ''} ${item.name || ''}`.toLowerCase();
                if (pType.includes('university') || pType.includes('college') || pType.includes('school') || pType.includes('universitas') || pType.includes('kampus')) icon = '🎓';
                else if (pType.includes('hospital') || pType.includes('clinic') || pType.includes('rumah sakit') || pType.includes('rsud')) icon = '🏥';
                else if (pType.includes('mall') || pType.includes('supermarket') || pType.includes('shop')) icon = '🛍️';
                else if (pType.includes('coffee') || pType.includes('cafe') || pType.includes('kopi') || pType.includes('tomoro') || pType.includes('restaurant')) icon = '☕';
                else if (pType.includes('fuel') || pType.includes('spbu')) icon = '⛽';

                matches.push({
                  name: item.name,
                  category: item.category || 'Lokasi / POI',
                  address: item.address || 'Indonesia',
                  icon: icon,
                  lat: lat,
                  lng: lng,
                  distStr: est.distStr,
                  timeStr: est.timeStr,
                  distKm: est.distKm,
                  source: item.source || 'search'
                });
              }
            });
          }
          matches.sort((a, b) => a.distKm - b.distKm);
          renderSearchResults(matches.slice(0, 12), query.trim());
        })
        .catch(() => {
          if (matches.length === 0) {
            renderSearchResults([], query.trim());
          }
        });
    }, 180);
  }

  // Render Daftar Hasil Pencarian
  function renderSearchResults(results, query) {
    if (!searchResultsDropdown || !searchResultsList) return;

    if (results.length === 0) {
      searchResultsList.innerHTML = `
        <div class="p-4 text-center text-slate-400 text-xs">
          <p class="font-semibold text-slate-300">Tidak ada tempat ditemukan untuk "${query}"</p>
          <p class="text-[11px] text-slate-500 mt-1">Coba ketik kata kunci lain seperti "universitas", nama kampus, atau mall.</p>
        </div>
      `;
      if (searchResultCountText) searchResultCountText.innerText = `0 Hasil Pencarian`;
      searchResultsDropdown.classList.remove('hidden');
      return;
    }

    if (searchResultCountText) {
      searchResultCountText.innerText = `${results.length} Tempat Ditemukan`;
    }

    let html = '';
    results.forEach((item, idx) => {
      const isCctv = item.source === 'cctv' || item.category === 'CCTV Live';
      const iconSvg = isCctv
        ? `<i data-lucide="video" class="w-4 h-4 text-blue-400 shrink-0"></i>`
        : `<i data-lucide="map-pin" class="w-4 h-4 text-slate-400 group-hover:text-blue-400 transition shrink-0"></i>`;

      html += `
        <div class="search-item flex items-center justify-between px-3.5 py-2.5 hover:bg-surface-800 cursor-pointer transition group" data-idx="${idx}">
          <div class="flex items-center space-x-3 min-w-0 flex-1">
            <div class="w-7 h-7 rounded-lg bg-surface-850 flex items-center justify-center shrink-0 border border-surface-700/60">
              ${iconSvg}
            </div>
            <div class="min-w-0 flex-1 pr-3">
              <h5 class="text-xs font-semibold text-slate-200 group-hover:text-white truncate">${item.name}</h5>
              <p class="text-[11px] text-slate-400 truncate mt-0.5">${item.address || item.category}</p>
            </div>
          </div>
          ${item.distStr ? `
            <div class="text-right shrink-0">
              <span class="text-xs text-slate-400 font-normal">${item.distStr}</span>
            </div>
          ` : ''}
        </div>
      `;
    });

    searchResultsList.innerHTML = html;
    if (window.lucide) lucide.createIcons({ root: searchResultsList });
    searchResultsDropdown.classList.remove('hidden');

    // Attach click listener ke setiap item
    const items = searchResultsList.querySelectorAll('.search-item');
    items.forEach(el => {
      el.addEventListener('click', () => {
        const idx = parseInt(el.getAttribute('data-idx'), 10);
        const selected = results[idx];
        if (selected) {
          selectPlace(selected);
        }
      });
    });
  }

  // Pengguna Memilih Salah Satu Tempat (Google Maps Place Selection)
  function selectPlace(place) {
    selectedPlace = place;
    if (searchResultsDropdown) searchResultsDropdown.classList.add('hidden');
    if (mainSearchInput) mainSearchInput.value = place.name;
    if (btnClearSearch) btnClearSearch.classList.remove('hidden');

    // Jika tempat adalah CCTV, langsung putar CCTV
    if (place.source === 'cctv' && place.cctvId) {
      showQuickCctvCard(place.cctvId);
      return;
    }

    // Fly ke tempat tersebut & jatuhkan Pin Tujuan Merah
    if (map) {
      map.flyTo([place.lat, place.lng], 15, { duration: 1.2 });
    }

    // Tampilkan / perbarui pin marker tempat
    if (destMarker) map.removeLayer(destMarker);
    const placeIcon = L.divIcon({
      className: 'custom-pin dest-pin',
      html: `
        <div class="relative flex items-center justify-center">
          <div class="w-7 h-7 rounded-full bg-red-600 border-2 border-white shadow-xl flex items-center justify-center text-white">
            <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/></svg>
          </div>
        </div>
      `,
      iconSize: [32, 32],
      iconAnchor: [16, 16]
    });
    destMarker = L.marker([place.lat, place.lng], { icon: placeIcon }).addTo(map);
    destMarker.bindTooltip(`<b>${place.name}</b><br><span class="text-[10px] text-slate-300">${place.distStr} dari lokasi Anda</span>`, {
      direction: 'top',
      className: 'bg-surface-800 text-white border-surface-700'
    }).openTooltip();

    // Tampilkan Place Detail Card di bawah layar (Google Maps Style)
    if (placeDetailCard) {
      const iconEl = document.getElementById('placeDetailIcon');
      if (iconEl) {
        const isCctv = place.source === 'cctv' || place.category === 'CCTV Live';
        iconEl.innerHTML = isCctv
          ? `<i data-lucide="video" class="w-4 h-4 text-blue-400"></i>`
          : `<i data-lucide="map-pin" class="w-4 h-4 text-blue-400"></i>`;
      }
      const titleEl = document.getElementById('placeDetailTitle');
      if (titleEl) titleEl.innerText = place.name;
      const catEl = document.getElementById('placeDetailCategory');
      if (catEl) catEl.innerText = place.address || place.category;
      const distEl = document.getElementById('placeDetailDistance');
      if (distEl) distEl.innerText = place.distStr;
      const etaEl = document.getElementById('placeDetailEta');
      if (etaEl) etaEl.innerText = `~${place.timeStr} berkendara`;

      placeDetailCard.classList.remove('hidden');
      if (window.lucide) lucide.createIcons();
    }
  }

  // Masuk ke Mode Petunjuk Arah / Rute (Google Maps Directions Mode)
  function openDirectionsMode(destPlace) {
    const target = destPlace || selectedPlace;
    if (!target) {
      showNotification("Pilih Tujuan", "Ketik nama tempat atau universitas terlebih dahulu.", "info");
      if (mainSearchInput) mainSearchInput.focus();
      return;
    }

    currentDestinationCoords = [target.lat, target.lng];
    currentDestinationName = target.name;

    // Sembunyikan search bar awal & place card
    if (googleSearchBar) googleSearchBar.classList.add('hidden');
    if (quickCategoryChips) quickCategoryChips.classList.add('hidden');
    if (placeDetailCard) placeDetailCard.classList.add('hidden');
    if (searchResultsDropdown) searchResultsDropdown.classList.add('hidden');

    // Tampilkan Google Maps Directions Bar
    if (googleDirectionsBar) googleDirectionsBar.classList.remove('hidden');
    if (inputDest) inputDest.value = target.name;
    if (inputOrig) inputOrig.value = currentOriginName || "Lokasi Anda saat ini (GPS)";

    isRouteActive = true;

    // Hitung rute aktual & tampilkan panel opsi rute alternatif
    recalculateRoutesFromGps();
    if (routePanel) routePanel.classList.remove('hidden');
    if (window.lucide) lucide.createIcons();
    showNotification("Rute Dibuat", `Menghitung jalur lalu lintas terbaik ke ${target.name}.`);
  }

  // Tutup Mode Rute & Bersihkan Peta (Kembali ke Tampilan Awal Bersih Google Maps)
  function closeDirectionsMode() {
    isRouteActive = false;
    currentDestinationCoords = null;
    currentDestinationName = "";
    selectedPlace = null;

    if (googleDirectionsBar) googleDirectionsBar.classList.add('hidden');
    if (googleSearchBar) googleSearchBar.classList.remove('hidden');
    if (quickCategoryChips) quickCategoryChips.classList.remove('hidden');
    if (placeDetailCard) placeDetailCard.classList.add('hidden');
    if (routePanel) routePanel.classList.add('hidden');
    if (mainSearchInput) mainSearchInput.value = '';
    if (btnClearSearch) btnClearSearch.classList.add('hidden');

    clearRoutes();
    showNotification("Rute Dihapus", "Peta kembali ke tampilan jelajah.");
  }

  // Pasang Event Listeners Google Maps
  if (mainSearchInput) {
    mainSearchInput.addEventListener('input', (e) => {
      const val = e.target.value;
      if (btnClearSearch) {
        if (val.length > 0) btnClearSearch.classList.remove('hidden');
        else btnClearSearch.classList.add('hidden');
      }

      if (searchDebounceTimer) clearTimeout(searchDebounceTimer);
      searchDebounceTimer = setTimeout(() => {
        performSearch(val);
      }, 220);
    });

    mainSearchInput.addEventListener('focus', () => {
      if (mainSearchInput.value.trim().length >= 2) {
        performSearch(mainSearchInput.value);
      }
    });

    mainSearchInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        performSearch(mainSearchInput.value);
      }
    });
  }

  if (btnClearSearch) {
    btnClearSearch.addEventListener('click', () => {
      if (mainSearchInput) mainSearchInput.value = '';
      btnClearSearch.classList.add('hidden');
      if (searchResultsDropdown) searchResultsDropdown.classList.add('hidden');
      if (placeDetailCard) placeDetailCard.classList.add('hidden');
      if (!isRouteActive && destMarker) {
        map.removeLayer(destMarker);
        destMarker = null;
      }
    });
  }

  if (btnOpenDirections) {
    btnOpenDirections.addEventListener('click', () => {
      if (selectedPlace) {
        openDirectionsMode(selectedPlace);
      } else {
        // Jika belum ada tujuan yang dipilih, buka Directions Mode dengan placeholder
        if (googleSearchBar) googleSearchBar.classList.add('hidden');
        if (quickCategoryChips) quickCategoryChips.classList.add('hidden');
        if (googleDirectionsBar) googleDirectionsBar.classList.remove('hidden');
        if (inputDest) {
          inputDest.focus();
        }
      }
    });
  }

  if (btnCloseDirections) {
    btnCloseDirections.addEventListener('click', closeDirectionsMode);
  }

  if (btnClosePlaceCard) {
    btnClosePlaceCard.addEventListener('click', () => {
      if (placeDetailCard) placeDetailCard.classList.add('hidden');
      if (!isRouteActive && destMarker) {
        map.removeLayer(destMarker);
        destMarker = null;
      }
    });
  }

  if (btnPlaceGetDirections) {
    btnPlaceGetDirections.addEventListener('click', () => {
      if (selectedPlace) openDirectionsMode(selectedPlace);
    });
  }

  if (btnPlaceViewCctv) {
    btnPlaceViewCctv.addEventListener('click', () => {
      if (selectedPlace && CCTV_CAMERAS.length > 0) {
        // Cari kamera terdekat dari tempat ini
        let nearestCam = null;
        let minDist = 999999;
        CCTV_CAMERAS.forEach(cam => {
          const d = calculateHaversineDistance(selectedPlace.lat, selectedPlace.lng, cam.coords[0], cam.coords[1]);
          if (d < minDist) {
            minDist = d;
            nearestCam = cam;
          }
        });
        if (nearestCam) {
          showQuickCctvCard(nearestCam.id);
          showNotification("CCTV Terdekat", `Membuka siaran ${nearestCam.name} (${minDist.toFixed(1)} km dari ${selectedPlace.name})`);
        }
      }
    });
  }

  // Tutup dropdown jika klik di luar search bar
  document.addEventListener('click', (e) => {
    if (!e.target.closest('#googleSearchBar') && !e.target.closest('#searchResultsDropdown') && !e.target.closest('#quickCategoryChips')) {
      if (searchResultsDropdown) searchResultsDropdown.classList.add('hidden');
    }
  });

  // Event listener untuk Input Tujuan pada Directions Mode
  if (btnSearch) {
    btnSearch.addEventListener('click', () => {
      const q = inputDest ? inputDest.value.trim() : '';
      if (q) performSearch(q);
    });
  }

  if (inputDest) {
    inputDest.addEventListener('keydown', async (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        const q = inputDest.value.trim();
        if (q) {
          const match = KNOWN_INDONESIAN_POIS.find(p => p.name.toLowerCase().includes(q.toLowerCase()));
          if (match) {
            openDirectionsMode(match);
          } else {
            performSearch(q);
          }
        }
      }
    });
  }

  if (inputOrig) {
    inputOrig.addEventListener('keydown', async (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        const q = inputOrig.value.trim();
        if (q && q.length > 2 && !q.includes('(-6.')) {
          try {
            const searchUrl = `/api/v1/search?q=${encodeURIComponent(q)}&lat=${currentOriginCoords[0]}&lng=${currentOriginCoords[1]}&limit=3`;
            const res = await fetch(searchUrl);
            if (res.ok) {
              const data = await res.json();
              if (data.results && data.results.length > 0) {
                const top = data.results[0];
                setCustomOrigin(top.lat, top.lng, top.name || q);
                return;
              }
            }
          } catch (err) {
            console.debug('Origin search error:', err);
          }
          if (isRouteActive) recalculateRoutesFromGps();
        }
      }
    });
  }

  if (btnSwap) {
    btnSwap.addEventListener('click', () => {
      if (!currentDestinationCoords) return;
      const tempCoords = [...currentOriginCoords];
      const tempName = currentOriginName;
      currentOriginCoords = [...currentDestinationCoords];
      currentOriginName = currentDestinationName;
      currentDestinationCoords = tempCoords;
      currentDestinationName = tempName;

      if (inputOrig) inputOrig.value = currentOriginName;
      if (inputDest) inputDest.value = currentDestinationName;

      recalculateRoutesFromGps();
      showNotification("Arah Rute Dibalik", "Titik awal dan tujuan telah ditukar.");
    });
  }

  if (btnGpsOrig) {
    btnGpsOrig.addEventListener('click', () => {
      if (userLocation) {
        currentOriginCoords = [userLocation.lat, userLocation.lng];
        currentOriginName = "Lokasi Anda saat ini (GPS)";
        if (inputOrig) inputOrig.value = currentOriginName;
        renderUserGpsMarker(userLocation.lat, userLocation.lng, userLocation.accuracy);
        if (isRouteActive) recalculateRoutesFromGps();
        showNotification("Titik Awal GPS", "Titik keberangkatan direset ke lokasi GPS perangkat.");
      } else {
        initGeolocation();
      }
    });
  }

  const btnCloseRoute = document.getElementById('btnCloseRoutePanel');
  if (btnCloseRoute && routePanel) {
    btnCloseRoute.addEventListener('click', () => {
      routePanel.classList.add('hidden');
    });
  }

  // Google Maps Style Live Navigation & Smart Jalan Tikus Simulation
  const btnStartNav = document.getElementById('btnStartNavigation');
  if (btnStartNav) {
    btnStartNav.addEventListener('click', startNavigationSimulation);
  }
  const btnStopNav = document.getElementById('btnStopNavigation');
  if (btnStopNav) {
    btnStopNav.addEventListener('click', stopNavigationSimulation);
  }
  const btnAcceptDetour = document.getElementById('btnAcceptDetour');
  if (btnAcceptDetour) {
    btnAcceptDetour.addEventListener('click', acceptDetourRoute);
  }
  const btnDismissDetour = document.getElementById('btnDismissDetour');
  if (btnDismissDetour) {
    btnDismissDetour.addEventListener('click', dismissDetour);
  }
}

// ============================================================================
// GOOGLE MAPS STYLE NAVIGATION SIMULATION & JALAN TIKUS AI AUTO-REROUTE
// ============================================================================
let isNavigating = false;
let navigationTimer = null;
let navVehicleMarker = null;
let navDensePath = [];
let navCurrentPathIndex = 0;
let isDetourActive = false;
let detourCountdownTimer = null;
let detourCountdownSec = 5;

// Web Audio API Sound Ping untuk Peringatan Macet
function playNavAlertSound() {
  try {
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(659.25, audioCtx.currentTime); // E5
    osc.frequency.setValueAtTime(880.00, audioCtx.currentTime + 0.12); // A5
    gain.gain.setValueAtTime(0.25, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.35);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + 0.35);
  } catch (e) {}
}

function calculateBearing(lat1, lon1, lat2, lon2) {
  const dLon = (lon2 - lon1) * Math.PI / 180;
  const y = Math.sin(dLon) * Math.cos(lat2 * Math.PI / 180);
  const x = Math.cos(lat1 * Math.PI / 180) * Math.sin(lat2 * Math.PI / 180) -
            Math.sin(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180) * Math.cos(dLon);
  const brng = Math.atan2(y, x) * 180 / Math.PI;
  return (brng + 360) % 360;
}

// Membuat titik-titik interpolasi halus di antara waypoint agar animasi mulus 60 FPS
function createDensePath(coords, stepResolution = 15) {
  const dense = [];
  for (let i = 0; i < coords.length - 1; i++) {
    const p1 = coords[i];
    const p2 = coords[i + 1];
    for (let s = 0; s < stepResolution; s++) {
      const t = s / stepResolution;
      dense.push([
        p1[0] + (p2[0] - p1[0]) * t,
        p1[1] + (p2[1] - p1[1]) * t
      ]);
    }
  }
  dense.push(coords[coords.length - 1]);
  return dense;
}

let navGpsWatchId = null;
let lastRerouteAt = 0;
let lastLockedGps = null;

function haversineMeters(lat1, lng1, lat2, lng2) {
  const R = 6371000;
  const toRad = (d) => (d * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLng = toRad(lng2 - lng1);
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLng / 2) * Math.sin(dLng / 2);
  return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

/**
 * Proyeksi posisi GPS ke segmen jalan terdekat pada polyline rute aktif.
 * Mengembalikan koordinat hasil snap, jarak deviasi (meter), sisa jarak jalan (meter), dan arah jalan (bearing).
 */
function snapPointToRoute(lat, lng, coords) {
  if (!coords || coords.length < 2) {
    return { snapped: [lat, lng], distMeters: Infinity, remainingMeters: 0, bearing: 0, segIdx: 0 };
  }

  let bestDist = Infinity;
  let bestPoint = [lat, lng];
  let bestSegIdx = 0;
  let bestT = 0;

  for (let i = 0; i < coords.length - 1; i++) {
    const [aLat, aLng] = coords[i];
    const [bLat, bLng] = coords[i + 1];
    const dx = bLat - aLat;
    const dy = bLng - aLng;
    const lenSq = dx * dx + dy * dy;
    let t = 0;
    if (lenSq > 0) {
      t = Math.max(0, Math.min(1, ((lat - aLat) * dx + (lng - aLng) * dy) / lenSq));
    }
    const pLat = aLat + t * dx;
    const pLng = aLng + t * dy;
    const d = haversineMeters(lat, lng, pLat, pLng);
    if (d < bestDist) {
      bestDist = d;
      bestPoint = [pLat, pLng];
      bestSegIdx = i;
      bestT = t;
    }
  }

  // Hitung sisa jarak menyusuri polyline jalan dari titik snap hingga tujuan
  let remainingMeters = haversineMeters(
    bestPoint[0],
    bestPoint[1],
    coords[bestSegIdx + 1][0],
    coords[bestSegIdx + 1][1],
  );
  for (let i = bestSegIdx + 1; i < coords.length - 1; i++) {
    remainingMeters += haversineMeters(coords[i][0], coords[i][1], coords[i + 1][0], coords[i + 1][1]);
  }

  const nextPt = coords[Math.min(bestSegIdx + 1, coords.length - 1)];
  const bearing = calculateBearing(bestPoint[0], bestPoint[1], nextPt[0], nextPt[1]);

  return {
    snapped: bestPoint,
    distMeters: bestDist,
    remainingMeters,
    bearing,
    segIdx: bestSegIdx,
    t: bestT,
  };
}

function updateLiveNavHud(lat, lng, speedKmh, snapInfo, route) {
  const speedEl = document.getElementById('navCurrentSpeed');
  const etaEl = document.getElementById('navEtaRemaining');
  const distEl = document.getElementById('navManeuverDist');
  const roadEl = document.getElementById('navRoadName');
  const instEl = document.getElementById('navNextInstruction');

  const remKm = Math.max(0.05, snapInfo.remainingMeters / 1000);
  const effectiveSpeed = speedKmh >= 5 ? speedKmh : 32;
  const remMin = Math.max(1, Math.round((remKm / effectiveSpeed) * 60));

  if (speedEl) {
    speedEl.innerHTML = `${Math.round(speedKmh)} <span class="text-[9px] font-normal text-slate-400">km/j</span>`;
  }
  if (etaEl) {
    etaEl.innerText = `${remMin} min • ${remKm.toFixed(1)} km`;
  }

  // Cari instruksi belokan riil terdekat di depan dari OSRM steps
  const steps = route.steps || [];
  let nextStep = null;
  let minStepDist = Infinity;
  for (let i = 0; i < steps.length; i++) {
    const d = haversineMeters(lat, lng, steps[i].lat, steps[i].lng);
    if (d > 15 && d < minStepDist) {
      minStepDist = d;
      nextStep = steps[i];
    }
  }

  if (nextStep) {
    if (distEl) {
      distEl.innerText =
        minStepDist >= 1000
          ? `${(minStepDist / 1000).toFixed(1)} km`
          : `${Math.max(10, Math.round(minStepDist / 10) * 10)} m`;
    }
    if (roadEl) roadEl.innerText = nextStep.road || route.name;
    if (instEl) instEl.innerText = nextStep.instruction;
  } else {
    if (distEl) distEl.innerText = `${remKm.toFixed(1)} km`;
    if (roadEl) roadEl.innerText = route.roadSummary || route.name;
    if (instEl) instEl.innerText = 'Ikuti jalan menuju titik tujuan';
  }
}

async function handleLiveNavGpsUpdate(pos) {
  if (!isNavigating) return;
  const { latitude, longitude, accuracy, speed, heading } = pos.coords;

  // Abaikan lonjakan sinyal GPS tidak akurat (>150m) jika sudah punya posisi terkunci
  if (lastLockedGps && accuracy && accuracy > 150) {
    return;
  }
  lastLockedGps = { lat: latitude, lng: longitude, accuracy: accuracy || 20 };
  userLocation = lastLockedGps;
  currentOriginCoords = [latitude, longitude];

  // Update lingkaran akurasi GPS
  renderUserGpsMarker(latitude, longitude, accuracy || 20);

  const route = ROUTE_DATA[activeRouteIndex];
  if (!route || !route.coords || route.coords.length < 2) return;

  const snap = snapPointToRoute(latitude, longitude, route.coords);
  const displayPos = snap.distMeters <= 40 ? snap.snapped : [latitude, longitude];
  const speedKmh = typeof speed === 'number' && speed > 0 ? speed * 3.6 : 0;
  const displayBearing =
    typeof heading === 'number' && !Number.isNaN(heading) && speedKmh >= 3 ? heading : snap.bearing;

  if (navVehicleMarker) {
    navVehicleMarker.setLatLng(displayPos);
    const pinEl = document.getElementById('navVehiclePin');
    if (pinEl) pinEl.style.transform = `rotate(${displayBearing}deg)`;
  }

  map.panTo(displayPos, { animate: true, duration: 0.35 });
  updateLiveNavHud(displayPos[0], displayPos[1], speedKmh, snap, route);

  // Cek tiba di tujuan (<= 35 meter)
  if (currentDestinationCoords) {
    const distToDest = haversineMeters(
      latitude,
      longitude,
      currentDestinationCoords[0],
      currentDestinationCoords[1],
    );
    if (distToDest <= 35) {
      finishNavigation();
      return;
    }
  }

  // Auto-Reroute real-time jika keluar jalur > 60 meter (throttle tiap 7 detik)
  const now = Date.now();
  if (snap.distMeters > 60 && now - lastRerouteAt > 7000 && currentDestinationCoords) {
    lastRerouteAt = now;
    showNotification('🔄 Menghitung Ulang Rute...', 'Anda keluar jalur, menyesuaikan rute jalan dari posisi GPS Anda.');
    await recalculateRoutesFromGps();
  }
}

function startNavigationSimulation() {
  const selRoute = ROUTE_DATA[activeRouteIndex];
  if (!selRoute || !selRoute.coords || selRoute.coords.length < 2) {
    showNotification('Navigasi Gagal', 'Silakan cari rute terlebih dahulu.', 'warning');
    return;
  }

  isNavigating = true;
  isDetourActive = false;
  navCurrentPathIndex = 0;

  // Tutup panel rute samping & tampilkan HUD navigasi atas
  const routePanel = document.getElementById('routePanel');
  if (routePanel) routePanel.classList.add('hidden');
  const navHud = document.getElementById('navigationHud');
  if (navHud) navHud.classList.remove('hidden');

  const startPt = userLocation ? [userLocation.lat, userLocation.lng] : selRoute.coords[0];
  const initSnap = snapPointToRoute(startPt[0], startPt[1], selRoute.coords);
  const placedPt = initSnap.distMeters <= 40 ? initSnap.snapped : startPt;

  // Marker Kendaraan / Chevron Navigasi
  if (navVehicleMarker) map.removeLayer(navVehicleMarker);
  const navIcon = L.divIcon({
    className: 'nav-vehicle-container',
    html: `
      <div id="navVehiclePin" class="nav-car-icon w-10 h-10 flex items-center justify-center" style="transform: rotate(${initSnap.bearing}deg);">
        <div class="w-8 h-8 rounded-full bg-gradient-to-tr from-blue-600 to-indigo-500 border-2 border-white shadow-2xl flex items-center justify-center text-white ring-4 ring-blue-500/30">
          <svg class="w-4.5 h-4.5 fill-white" viewBox="0 0 24 24"><path d="M12 2L4.5 20.29l.71.71L12 18l6.79 3 .71-.71z"/></svg>
        </div>
      </div>
    `,
    iconSize: [40, 40],
    iconAnchor: [20, 20],
  });

  navVehicleMarker = L.marker(placedPt, { icon: navIcon, zIndexOffset: 2000 }).addTo(map);
  map.flyTo(placedPt, 17, { duration: 1.0 });
  updateLiveNavHud(placedPt[0], placedPt[1], 0, initSnap, selRoute);

  // Gunakan GPS real-time perangkat (watchPosition) agar akurat mengikuti perjalanan nyata
  if (navigator.geolocation) {
    if (navGpsWatchId !== null) {
      navigator.geolocation.clearWatch(navGpsWatchId);
    }
    showNotification(
      'Navigasi GPS Aktif',
      'Mengikuti posisi GPS Anda secara real-time di sepanjang jalan (auto-reroute aktif).',
    );
    navGpsWatchId = navigator.geolocation.watchPosition(
      (pos) => {
        void handleLiveNavGpsUpdate(pos);
      },
      (err) => {
        console.warn('Nav GPS watch error:', err);
        showNotification(
          'Sinyal GPS Lemah',
          'Pastikan izin lokasi & GPS aktif agar posisi di peta bergerak akurat.',
          'warning',
        );
      },
      {
        enableHighAccuracy: true,
        timeout: 10000,
        maximumAge: 1000,
      },
    );
  } else {
    showNotification('GPS Tidak Didukung', 'Browser tidak mendukung sensor GPS real-time.', 'warning');
  }
}

async function acceptDetourRoute() {
  if (detourCountdownTimer) clearInterval(detourCountdownTimer);
  const alertBanner = document.getElementById('detourAlertBanner');
  if (alertBanner) alertBanner.classList.add('hidden');

  isDetourActive = true;
  const currPos = userLocation ? [userLocation.lat, userLocation.lng] : currentOriginCoords;
  const destPos = currentDestinationCoords;
  if (!destPos) return;

  // Gunakan rute jalan riil alternatif dari OSRM (TIDAK pernah menggambar garis lurus buatan!)
  const altResp = await fetchRoadRoutesFromApi(currPos, destPos);
  const altRoutes = altResp?.routes || [];
  if (altRoutes.length > 0) {
    const picked = altRoutes.length > 1 ? altRoutes[1] : altRoutes[0];
    ROUTE_DATA[activeRouteIndex].coords = picked.coords;
    ROUTE_DATA[activeRouteIndex].steps = picked.steps || [];
    ROUTE_DATA[activeRouteIndex].distance = `${picked.distance_km.toFixed(1)} km`;
    ROUTE_DATA[activeRouteIndex].time = `${picked.duration_min} min`;
    ROUTE_DATA[activeRouteIndex].isDetour = true;
    renderRoutes();
    showNotification(
      '🔀 Dialihkan ke Rute Alternatif!',
      `Mengikuti jalan alternatif riil (${picked.distance_km.toFixed(1)} km · ${picked.duration_min} mnt).`,
    );
  }
}

function dismissDetour() {
  if (detourCountdownTimer) clearInterval(detourCountdownTimer);
  const alertBanner = document.getElementById('detourAlertBanner');
  if (alertBanner) alertBanner.classList.add('hidden');
  showNotification('Tetap di Rute', 'Anda memilih bertahan di jalur utama.');
}

function stopNavigationSimulation() {
  isNavigating = false;
  if (navigationTimer) {
    clearInterval(navigationTimer);
    navigationTimer = null;
  }
  if (navGpsWatchId !== null && navigator.geolocation) {
    navigator.geolocation.clearWatch(navGpsWatchId);
    navGpsWatchId = null;
  }
  if (detourCountdownTimer) {
    clearInterval(detourCountdownTimer);
    detourCountdownTimer = null;
  }

  if (navVehicleMarker) {
    map.removeLayer(navVehicleMarker);
    navVehicleMarker = null;
  }

  const navHud = document.getElementById('navigationHud');
  if (navHud) navHud.classList.add('hidden');
  const alertBanner = document.getElementById('detourAlertBanner');
  if (alertBanner) alertBanner.classList.add('hidden');
  const routePanel = document.getElementById('routePanel');
  if (routePanel) routePanel.classList.remove('hidden');

  renderRoutes();
  showNotification('Navigasi Berhenti', 'Navigasi GPS real-time telah dihentikan.');
}

function finishNavigation() {
  stopNavigationSimulation();
  showNotification("🎉 Tiba di Tujuan!", "Anda telah sampai di lokasi tujuan dengan lancar!");
}

function openDocsModal() {
  document.getElementById('docsModal').classList.remove('hidden');
}

function closeDocsModal() {
  document.getElementById('docsModal').classList.add('hidden');
}

function closeFullscreenModal() {
  document.getElementById('cctvFullscreenModal').classList.add('hidden');
}

function switchModalTab(tabIndex) {
  for (let i = 1; i <= 4; i++) {
    const tabContent = document.getElementById(`modalTab${i}`);
    const tabBtn = document.getElementById(`modalTab${i}Btn`);
    if (i === tabIndex) {
      tabContent.classList.remove('hidden');
      tabBtn.className = "px-3 py-1.5 rounded-lg bg-indigo-600 text-white font-semibold text-xs";
    } else {
      tabContent.classList.add('hidden');
      tabBtn.className = "px-3 py-1.5 rounded-lg bg-surface-750 text-slate-400 hover:text-white font-semibold text-xs";
    }
  }
}
