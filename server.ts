import 'dotenv/config';
import express, { Request, Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';
import {
  addClassInStore,
  authenticateSchoolUser,
  createSessionToken,
  deletePackageInStore,
  getScopedDatabaseForUser,
  pullDirtyChangesAndPushAdminSnapshot,
  saveAttemptInStore,
  savePackageInStore,
  saveSubjectInStore,
  SessionPayload,
  verifyFirebaseAdminIdToken,
  verifySessionToken,
} from './serverStore';
import { AppDatabase, AssessmentPackage, StudentAttempt, Subject } from './src/types';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

interface StageQuestionCounts {
  pg?: number;
  pgk?: number;
  bsm?: number;
  jodoh?: number;
  uraian?: number;
}

interface GenerateAssessmentBody {
  subjectName?: string;
  kelasTarget?: string;
  topic?: string;
  learningObjectives?: string;
  difficulty?: string;
  includeInitial?: boolean;
  initialCount?: number;
  initialCounts?: StageQuestionCounts;
  includeFormative?: boolean;
  includeFormativeCase?: boolean;
  formativeCounts?: StageQuestionCounts;
  includeSumatif?: boolean;
  sumatifCounts?: StageQuestionCounts;
}

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error(
      'GEMINI_API_KEY belum dikonfigurasi pada panel Secrets/Environment server.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function clampCounts(counts?: StageQuestionCounts, fallbackPg = 0) {
  return {
    pg: Math.min(8, Math.max(0, Number(counts?.pg ?? fallbackPg))),
    pgk: Math.min(5, Math.max(0, Number(counts?.pgk ?? 0))),
    bsm: Math.min(5, Math.max(0, Number(counts?.bsm ?? 0))),
    jodoh: Math.min(5, Math.max(0, Number(counts?.jodoh ?? 0))),
    uraian: Math.min(5, Math.max(0, Number(counts?.uraian ?? 0))),
  };
}

function formatStageCompositionPrompt(
  label: string,
  c: { pg: number; pgk: number; bsm: number; jodoh: number; uraian: number },
  targetTotalPoints?: number
): string {
  const total = c.pg + c.pgk + c.bsm + c.jodoh + c.uraian;
  if (total === 0) {
    return `${label}: kembalikan array kosong [].`;
  }
  return `${label}: hasilkan tepat ${total} soal dengan komposisi:
   - ${c.pg} soal tipe "pg" (Pilihan Ganda dengan 4 opsi string di options dan correctIndex 0..3 menunjuk 1 jawaban benar)
   - ${c.pgk} soal tipe "pgk" (Pilihan Ganda Kompleks dengan 4 opsi string di options dan correctIndices berisi 2 atau 3 indeks jawaban benar)
   - ${c.bsm} soal tipe "bsm" (Benar/Salah Majemuk berisi 3 pernyataan di field statements dengan text dan isTrue boolean)
   - ${c.jodoh} soal tipe "jodoh" (Menjodohkan berisi 3-4 pasangan pada field matchingPairs dengan leftText sebagai pernyataan/konsep kiri dan rightText sebagai pasangan jawaban kanan yang tepat)
   - ${c.uraian} soal tipe "uraian" (Uraian singkat / esai dengan field keywords array 3-5 kata kunci dan rubricHint)${
     targetTotalPoints ? `\n   Pastikan total bobot poin (points) untuk ${label} berjumlah ${targetTotalPoints}.` : ''
   }`;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

interface ParsedApiError {
  statusCode: number;
  statusText: string;
  message: string;
  retryable: boolean;
}

function parseGeminiError(err: unknown): ParsedApiError {
  let statusCode = 500;
  let statusText = 'INTERNAL';
  let rawMessage =
    err instanceof Error ? err.message : 'Terjadi kesalahan saat menghubungi layanan generatif.';

  const errObj = err as { status?: number; code?: number; message?: string } | null;
  if (errObj && typeof errObj.status === 'number') statusCode = errObj.status;
  else if (errObj && typeof errObj.code === 'number') statusCode = errObj.code;

  // SDK often embeds JSON error payload inside err.message
  const jsonStart = rawMessage.indexOf('{');
  if (jsonStart !== -1) {
    try {
      const parsed = JSON.parse(rawMessage.slice(jsonStart)) as {
        error?: { code?: number; message?: string; status?: string };
      };
      if (parsed?.error) {
        if (typeof parsed.error.code === 'number') statusCode = parsed.error.code;
        if (parsed.error.status) statusText = parsed.error.status;
        if (parsed.error.message) rawMessage = parsed.error.message;
      }
    } catch {
      // keep rawMessage
    }
  }

  const lower = rawMessage.toLowerCase();
  const is503 =
    statusCode === 503 ||
    statusText === 'UNAVAILABLE' ||
    lower.includes('high demand') ||
    lower.includes('unavailable') ||
    lower.includes('overloaded');
  const is429 =
    statusCode === 429 ||
    statusText === 'RESOURCE_EXHAUSTED' ||
    lower.includes('rate limit') ||
    lower.includes('quota');
  const isTransient =
    is503 ||
    is429 ||
    statusCode === 500 ||
    statusCode === 502 ||
    statusCode === 504 ||
    lower.includes('econnreset') ||
    lower.includes('etimedout') ||
    lower.includes('fetch failed');

  if (is503) statusCode = 503;
  else if (is429) statusCode = 429;

  return {
    statusCode,
    statusText: is503 ? 'UNAVAILABLE' : is429 ? 'RESOURCE_EXHAUSTED' : statusText,
    message: rawMessage,
    retryable: isTransient,
  };
}

async function generateWithRetryAndFallback(
  ai: GoogleGenAI,
  prompt: string,
  responseSchema: Record<string, unknown>
) {
  const attempts: Array<{ model: string; delayMs: number }> = [
    { model: 'gemini-4-hydrogen', delayMs: 0 },
    { model: 'gemini-4-hydrogen', delayMs: 900 },
    { model: 'gemini-4-hydrogen', delayMs: 2200 },
    { model: 'gemini-3.1-flash-lite', delayMs: 800 },
    { model: 'gemini-3.1-flash-lite', delayMs: 1800 },
  ];

  let lastErr: unknown;

  for (let i = 0; i < attempts.length; i++) {
    const { model, delayMs } = attempts[i];
    if (delayMs > 0) {
      const jitter = Math.floor(Math.random() * 350);
      await sleep(delayMs + jitter);
    }

    try {
      const response = await ai.models.generateContent({
        model,
        contents: prompt,
        config: {
          systemInstruction:
            'Anda menghasilkan JSON valid sesuai skema untuk platform asesmen pembelajaran mendalam SMK Indonesia. Seluruh konten berkualitas pedagogis tinggi, kontekstual, dan bebas dari kata diagnostik.',
          responseMimeType: 'application/json',
          responseSchema,
        },
      });
      return { response, modelUsed: model };
    } catch (err: unknown) {
      lastErr = err;
      const parsed = parseGeminiError(err);
      console.warn(
        `Gemini attempt ${i + 1}/${attempts.length} (${model}) failed [${parsed.statusCode} ${parsed.statusText}]: ${parsed.message}`
      );
      if (!parsed.retryable) {
        throw err;
      }
    }
  }

  throw lastErr;
}

function extractBearerToken(req: Request): string {
  const header = req.headers.authorization || '';
  if (!header.startsWith('Bearer ')) return '';
  return header.slice(7).trim();
}

function requireSchoolSession(req: Request, res: Response): SessionPayload | null {
  const token = extractBearerToken(req);
  if (!token) {
    res.status(401).json({ error: 'Sesi masuk diperlukan.' });
    return null;
  }
  const session = verifySessionToken(token);
  if (!session) {
    res.status(401).json({ error: 'Sesi tidak valid atau telah berakhir. Silakan masuk kembali.' });
    return null;
  }
  return session;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '3mb' }));

  // ==================== AUTH: GURU & MURID (USERNAME + PASSWORD) ====================
  app.post('/api/auth/login', (req, res) => {
    const body = (req.body || {}) as {
      username?: unknown;
      password?: unknown;
      roleFilter?: unknown;
    };
    if (typeof body.username !== 'string' || typeof body.password !== 'string') {
      res.status(400).json({ error: 'Username dan kata sandi wajib berupa teks.' });
      return;
    }

    const result = authenticateSchoolUser(
      body.username,
      body.password,
      typeof body.roleFilter === 'string' ? body.roleFilter : undefined
    );

    if (result.error || !result.user) {
      res.status(result.status || 401).json({ error: result.error || 'Gagal masuk.' });
      return;
    }

    const token = createSessionToken(result.user);
    const scopedDb = getScopedDatabaseForUser({
      userId: result.user.id,
      username: result.user.username,
      role: result.user.role,
      exp: Date.now() + 60_000,
    });

    res.json({
      token,
      user: result.user,
      db: scopedDb,
    });
  });

  // ==================== SCOPED DATA API FOR GURU & MURID ====================
  app.get('/api/data/state', (req, res) => {
    const session = requireSchoolSession(req, res);
    if (!session) return;
    const scopedDb = getScopedDatabaseForUser(session);
    if (!scopedDb) {
      res.status(404).json({ error: 'Profil pengguna tidak ditemukan.' });
      return;
    }
    res.json({ db: scopedDb });
  });

  app.post('/api/data/classes', (req, res) => {
    const session = requireSchoolSession(req, res);
    if (!session) return;
    if (session.role !== 'guru' && session.role !== 'admin') {
      res.status(403).json({ error: 'Hanya Guru atau Admin yang dapat menambah kelas.' });
      return;
    }
    const className = typeof req.body?.className === 'string' ? req.body.className : '';
    const classes = addClassInStore(className);
    res.json({ classes });
  });

  app.post('/api/data/subjects', (req, res) => {
    const session = requireSchoolSession(req, res);
    if (!session) return;
    if (session.role !== 'guru' && session.role !== 'admin') {
      res.status(403).json({ error: 'Hanya Guru atau Admin yang dapat menambah mata pelajaran.' });
      return;
    }
    const subject = req.body?.subject as Subject | undefined;
    if (!subject || typeof subject.id !== 'string' || typeof subject.name !== 'string') {
      res.status(400).json({ error: 'Data mata pelajaran tidak valid.' });
      return;
    }
    const out = saveSubjectInStore(subject, session.role === 'guru' ? session.userId : undefined);
    res.json(out);
  });

  app.put('/api/data/packages/:id', (req, res) => {
    const session = requireSchoolSession(req, res);
    if (!session) return;
    if (session.role !== 'guru' && session.role !== 'admin') {
      res.status(403).json({ error: 'Hanya Guru atau Admin yang dapat menyimpan paket asesmen.' });
      return;
    }
    const pkg = req.body?.pkg as AssessmentPackage | undefined;
    if (!pkg || pkg.id !== req.params.id || typeof pkg.topic !== 'string') {
      res.status(400).json({ error: 'Payload paket asesmen tidak valid.' });
      return;
    }
    const saved = savePackageInStore(pkg, session);
    if (!saved.ok) {
      res.status(saved.status || 403).json({ error: saved.error });
      return;
    }
    res.json({ package: saved.package });
  });

  app.delete('/api/data/packages/:id', (req, res) => {
    const session = requireSchoolSession(req, res);
    if (!session) return;
    if (session.role !== 'guru' && session.role !== 'admin') {
      res.status(403).json({ error: 'Hanya Guru atau Admin yang dapat menghapus paket asesmen.' });
      return;
    }
    const del = deletePackageInStore(req.params.id, session);
    if (!del.ok) {
      res.status(del.status || 403).json({ error: del.error });
      return;
    }
    res.json({ ok: true });
  });

  app.put('/api/data/attempts/:id', (req, res) => {
    const session = requireSchoolSession(req, res);
    if (!session) return;
    const attempt = req.body?.attempt as StudentAttempt | undefined;
    if (!attempt || attempt.id !== req.params.id || typeof attempt.packageId !== 'string') {
      res.status(400).json({ error: 'Payload pengerjaan murid tidak valid.' });
      return;
    }
    const saved = saveAttemptInStore(attempt, session);
    if (!saved.ok) {
      res.status(saved.status || 403).json({ error: saved.error });
      return;
    }
    res.json({ attempt: saved.attempt });
  });

  // ==================== ADMIN FIREBASE <-> SERVER SYNC ====================
  app.post('/api/sync/admin-reconcile', async (req, res) => {
    const idToken = extractBearerToken(req);
    const verifiedAdmin = await verifyFirebaseAdminIdToken(idToken);
    if (!verifiedAdmin) {
      res.status(401).json({ error: 'Token Firebase Admin tidak valid atau belum terverifikasi.' });
      return;
    }
    const adminDb = req.body?.db as AppDatabase | undefined;
    if (!adminDb || !Array.isArray(adminDb.users) || !Array.isArray(adminDb.subjects)) {
      res.status(400).json({ error: 'Snapshot database sekolah tidak lengkap.' });
      return;
    }
    const dirty = pullDirtyChangesAndPushAdminSnapshot(adminDb);
    res.json({ ok: true, dirty });
  });

  // Endpoint Generatif Soal Asesmen Pembelajaran Mendalam berbasis TP
  app.post('/api/generate-assessment', async (req, res) => {
    try {
      const token = extractBearerToken(req);
      const schoolSession = token ? verifySessionToken(token) : null;
      const isSchoolGuruOrAdmin =
        Boolean(schoolSession && (schoolSession.role === 'guru' || schoolSession.role === 'admin'));
      const isFirebaseAdmin = !isSchoolGuruOrAdmin && token
        ? Boolean(await verifyFirebaseAdminIdToken(token))
        : false;

      if (!isSchoolGuruOrAdmin && !isFirebaseAdmin) {
        res.status(401).json({
          error: 'Sesi Guru atau Admin diperlukan untuk menggunakan Generator Soal TP.',
        });
        return;
      }

      const body = (req.body || {}) as GenerateAssessmentBody;
      const subjectName = String(body.subjectName || '').trim();
      const kelasTarget = String(body.kelasTarget || 'X SMK').trim();
      const topic = String(body.topic || '').trim();
      const learningObjectives = String(body.learningObjectives || '').trim();
      const difficulty = String(body.difficulty || 'Menengah & Kontekstual SMK').trim();

      if (!learningObjectives || learningObjectives.length < 8) {
        res.status(400).json({
          error: 'Tujuan Pembelajaran (TP) wajib diisi minimal 8 karakter agar soal yang dihasilkan relevan.',
        });
        return;
      }

      const includeInitial = body.includeInitial !== false;
      const includeFormative = body.includeFormative !== false;
      const includeSumatif = body.includeSumatif !== false;

      const awalPgTotal = includeInitial
        ? Math.min(8, Math.max(1, Number(body.initialCounts?.pg ?? body.initialCount) || 3))
        : 0;

      const sumatifCounts = includeSumatif
        ? clampCounts(body.sumatifCounts ?? { pg: 2, pgk: 1, bsm: 1, jodoh: 1, uraian: 1 })
        : { pg: 0, pgk: 0, bsm: 0, jodoh: 0, uraian: 0 };

      const totalSumatif =
        sumatifCounts.pg +
        sumatifCounts.pgk +
        sumatifCounts.bsm +
        sumatifCounts.jodoh +
        sumatifCounts.uraian;

      const ai = getAiClient();

      const prompt = `Anda adalah ahli perancang asesmen Kurikulum Merdeka SMK dan Pembelajaran Mendalam (Deep Learning: Memahami, Mengaplikasi, Merefleksi) di SMKN 1 Sidayu Gresik.
PENTING: Jangan pernah menggunakan kata "diagnostik" pada teks apa pun; selalu gunakan istilah "asesmen awal" atau "pemetaan awal".

Buatkan instrumen asesmen lengkap dalam Bahasa Indonesia baku yang komunikatif sesuai identitas berikut:
- Mata Pelajaran: ${subjectName || 'Mata Pelajaran SMK'}
- Kelas / Fase: ${kelasTarget}
- Topik / Materi: ${topic || 'Sesuai Tujuan Pembelajaran'}
- Tujuan Pembelajaran (TP): ${learningObjectives}
- Tingkat Kedalaman & Konteks: ${difficulty}

Ketentuan bentuk soal per tahap yang HARUS dipatuhi:
1. ${
        awalPgTotal > 0
          ? `Asesmen Awal (initialQuestions): hasilkan tepat ${awalPgTotal} soal khusus bentuk Pilihan Ganda ("pg") dengan 4 opsi string di options dan correctIndex 0..3 untuk memetakan kesiapan belajar awal murid.`
          : 'Asesmen Awal (initialQuestions): kembalikan array kosong [].'
      }
   ${
     includeInitial
       ? 'Sertakan juga readinessRule dengan batas persentase (dasarMaxPercent misal 50, menengahMaxPercent misal 80) dan umpan balik konkret untuk kategori Dasar, Menengah, dan Lanjut.'
       : ''
   }
2. ${
        includeFormative
          ? 'Asesmen Formatif Berbasis Studi Kasus (formative): wajib sertakan 1 skenario Studi Kasus kontekstual dunia kerja/SMK (caseTitle, caseScenario, casePrompt), 3-4 butir Ceklis Penilaian Diri (checklistItems), dan 2-3 Pertanyaan Jurnal Refleksi metakognitif (reflectionQuestions). Kembalikan array kosong [] pada formative.questions.'
          : 'Asesmen Formatif (formative): isi string kosong dan array kosong pada semua field termasuk questions.'
      }
3. ${formatStageCompositionPrompt('Asesmen Sumatif (sumatifQuestions)', sumatifCounts, totalSumatif > 0 ? 100 : undefined)}`;

      const questionItemSchema = {
        type: Type.OBJECT,
        properties: {
          type: { type: Type.STRING, description: 'Harus salah satu: pg, pgk, bsm, jodoh, uraian' },
          prompt: { type: Type.STRING },
          points: { type: Type.INTEGER },
          options: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
          },
          correctIndex: { type: Type.INTEGER },
          correctIndices: {
            type: Type.ARRAY,
            items: { type: Type.INTEGER },
          },
          statements: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                text: { type: Type.STRING },
                isTrue: { type: Type.BOOLEAN },
              },
              required: ['text', 'isTrue'],
            },
          },
          matchingPairs: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                leftText: { type: Type.STRING },
                rightText: { type: Type.STRING },
              },
              required: ['leftText', 'rightText'],
            },
          },
          keywords: {
            type: Type.ARRAY,
            items: { type: Type.STRING },
          },
          rubricHint: { type: Type.STRING },
        },
        required: ['type', 'prompt', 'points'],
      };

      const responseSchema = {
        type: Type.OBJECT,
        properties: {
          initialQuestions: {
            type: Type.ARRAY,
            items: questionItemSchema,
          },
          readinessRule: {
            type: Type.OBJECT,
            properties: {
              dasarMaxPercent: { type: Type.INTEGER },
              menengahMaxPercent: { type: Type.INTEGER },
              dasarFeedback: { type: Type.STRING },
              menengahFeedback: { type: Type.STRING },
              lanjutFeedback: { type: Type.STRING },
            },
            required: [
              'dasarMaxPercent',
              'menengahMaxPercent',
              'dasarFeedback',
              'menengahFeedback',
              'lanjutFeedback',
            ],
          },
          formative: {
            type: Type.OBJECT,
            properties: {
              caseTitle: { type: Type.STRING },
              caseScenario: { type: Type.STRING },
              casePrompt: { type: Type.STRING },
              checklistItems: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
              },
              reflectionQuestions: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
              },
              questions: {
                type: Type.ARRAY,
                items: questionItemSchema,
              },
            },
            required: [
              'caseTitle',
              'caseScenario',
              'casePrompt',
              'checklistItems',
              'reflectionQuestions',
              'questions',
            ],
          },
          sumatifQuestions: {
            type: Type.ARRAY,
            items: questionItemSchema,
          },
        },
        required: ['initialQuestions', 'readinessRule', 'formative', 'sumatifQuestions'],
      };

      const { response, modelUsed } = await generateWithRetryAndFallback(ai, prompt, responseSchema);

      const rawText = (response.text || '').trim();
      if (!rawText) {
        res.status(502).json({
          error: 'Model AI mengembalikan respons kosong. Silakan coba generate ulang.',
          retryable: true,
        });
        return;
      }

      const generated = JSON.parse(rawText);
      res.json({ generated, modelUsed });
    } catch (err: unknown) {
      const parsed = parseGeminiError(err);
      console.error('Error /api/generate-assessment:', err);

      if (parsed.statusCode === 503) {
        res.status(503).json({
          error:
            'Layanan AI sedang mengalami lonjakan permintaan sementara (503). Sistem telah mencoba ulang otomatis — silakan tunggu beberapa detik lalu klik Generate ulang.',
          code: 503,
          status: 'UNAVAILABLE',
          retryable: true,
        });
        return;
      }

      if (parsed.statusCode === 429) {
        res.status(429).json({
          error:
            'Batas permintaan layanan AI tercapai sementara (429). Mohon tunggu sejenak lalu coba lagi.',
          code: 429,
          status: 'RESOURCE_EXHAUSTED',
          retryable: true,
        });
        return;
      }

      res.status(parsed.statusCode >= 400 && parsed.statusCode < 600 ? parsed.statusCode : 500).json({
        error: parsed.message,
        code: parsed.statusCode,
        retryable: parsed.retryable,
      });
    }
  });

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
