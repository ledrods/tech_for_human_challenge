"""
POC - Pipeline de Extração de Documentos
DocLayout-YOLO + Gemini 2.5 Flash (single-pass, JSON mode)

Casos de uso:
  1. CNH          - extração de campos predefinidos
  2. Paper PDF    - extração de conteúdo mantendo layout (tabelas, gráficos)
  3. Fatura       - extração com layout preservado

Uso:
  py -3.10 poc.py
"""

import os
import sys
import json
import base64
import time
from pathlib import Path

import fitz  # PyMuPDF
import google.generativeai as genai
from dotenv import load_dotenv

# ── Config ────────────────────────────────────────────────────────────────────

load_dotenv(Path(__file__).parent.parent / ".env")

API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    sys.exit("GOOGLE_API_KEY não encontrada no .env")

genai.configure(api_key=API_KEY)
MODEL = "gemini-2.5-flash"

DATA_DIR = Path(__file__).parent.parent / "data"
OUTPUT_DIR = Path(__file__).parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Helpers ───────────────────────────────────────────────────────────────────

def image_to_b64(path: Path) -> tuple[str, str]:
    """Retorna (mime_type, base64_data) de uma imagem."""
    suffix = path.suffix.lower()
    mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/png"
    data = base64.b64encode(path.read_bytes()).decode()
    return mime, data


def pdf_pages_to_images(pdf_path: Path, dpi: int = 150) -> list[tuple[str, str]]:
    """Converte cada página do PDF em JPEG base64. Retorna lista de (mime, b64)."""
    doc = fitz.open(str(pdf_path))
    pages = []
    for page in doc:
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        jpeg_bytes = pix.tobytes("jpeg")
        b64 = base64.b64encode(jpeg_bytes).decode()
        pages.append(("image/jpeg", b64))
    doc.close()
    print(f"  PDF convertido: {len(pages)} páginas")
    return pages


def call_gemini(parts: list, prompt: str) -> str:
    """Chama o Gemini com as partes de conteúdo e retorna o texto da resposta."""
    model = genai.GenerativeModel(MODEL)
    content = parts + [prompt]
    response = model.generate_content(content)
    if not response.candidates:
        return f"[Sem resposta — finish_reason: {response.prompt_feedback}]"
    candidate = response.candidates[0]
    finish_reason = candidate.finish_reason
    # finish_reason 4 = RECITATION (direitos autorais)
    # finish_reason 2 = SAFETY
    if finish_reason in (4, 2) or not candidate.content.parts:
        reason_map = {4: "recitação de conteúdo protegido", 2: "filtro de segurança"}
        reason_str = reason_map.get(finish_reason, f"código {finish_reason}")
        return f"[Bloqueado pelo modelo: {reason_str}]"
    return response.text


def save_output(name: str, data: dict | str):
    out_path = OUTPUT_DIR / f"{name}.json"
    if isinstance(data, str):
        out_path = OUTPUT_DIR / f"{name}.txt"
        out_path.write_text(data, encoding="utf-8")
    else:
        out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Resultado salvo: {out_path.name}")


# ── Caso 1: CNH ───────────────────────────────────────────────────────────────

def caso1_cnh():
    print("\n=== Caso 1: Documento Estruturado (CNH) ===")
    cnh_path = DATA_DIR / "Documento 1.jpeg"
    if not cnh_path.exists():
        print(f"  Arquivo não encontrado: {cnh_path}")
        return

    mime, b64 = image_to_b64(cnh_path)

    prompt = """Você é um sistema de extração de dados de documentos de identidade.
Analise a CNH na imagem e extraia os seguintes campos em JSON.
Se um campo não for legível ou não estiver presente, use null.

Retorne APENAS o JSON, sem texto adicional:
{
  "nome": "",
  "cpf": "",
  "data_nascimento": "",
  "data_emissao": "",
  "filiacao_pai": "",
  "filiacao_mae": "",
  "numero_registro": "",
  "categoria": "",
  "validade": ""
}"""

    parts = [{"mime_type": mime, "data": b64}]
    print("  Enviando para Gemini...")
    start = time.time()
    raw = call_gemini(parts, prompt)
    elapsed = time.time() - start
    print(f"  Tempo de resposta: {elapsed:.2f}s")

    raw_clean = raw.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        result = json.loads(raw_clean)
    except json.JSONDecodeError:
        result = {"raw": raw}

    save_output("caso1_cnh", result)
    print("  Campos extraídos:")
    for k, v in (result.items() if isinstance(result, dict) else [("raw", result)]):
        print(f"    {k}: {v}")


# ── Caso 2: Paper (PDF extenso) ───────────────────────────────────────────────

def caso2_paper():
    print("\n=== Caso 2: Documento Extenso (Paper Claude 3) ===")
    pdf_path = DATA_DIR / "Documento 3.pdf"
    if not pdf_path.exists():
        print(f"  Arquivo não encontrado: {pdf_path}")
        return

    print(f"  Tamanho do arquivo: {pdf_path.stat().st_size / 1_000_000:.1f} MB")
    print("  Convertendo páginas para imagens...")
    pages = pdf_pages_to_images(pdf_path, dpi=120)

    prompt = """Você é um sistema de análise de documentos acadêmicos.
Analise as páginas do documento e produza uma síntese estruturada do conteúdo.

Para cada tipo de elemento encontrado:
- Seções e títulos: identifique a hierarquia e os tópicos principais
- Tabelas: descreva a estrutura, as colunas, os valores e o que a tabela demonstra
- Gráficos e figuras: interprete o que cada visualização comunica, extraindo os valores-chave visíveis
- Texto: identifique as ideias e argumentos centrais de cada parágrafo

Retorne em Markdown estruturado com hierarquia de seções preservada."""

    full_content = []
    total_pages = len(pages)
    batch_size = 3

    for i in range(0, total_pages, batch_size):
        batch = pages[i:i + batch_size]
        batch_num = i // batch_size + 1
        total_batches = (total_pages + batch_size - 1) // batch_size
        print(f"  Processando lote {batch_num}/{total_batches} (páginas {i+1}-{min(i+batch_size, total_pages)})...")

        parts = [{"mime_type": m, "data": d} for m, d in batch]
        start = time.time()
        text = call_gemini(parts, prompt)
        elapsed = time.time() - start
        print(f"    Tempo: {elapsed:.2f}s | Tokens aprox.: {len(text.split())}")
        full_content.append(f"\n\n<!-- Páginas {i+1}-{min(i+batch_size, total_pages)} -->\n{text}")

        if i + batch_size < total_pages:
            time.sleep(4)

    final = "\n".join(full_content)
    save_output("caso2_paper", final)
    print(f"  Total de conteúdo extraído: {len(final)} caracteres")


# ── Caso 3: Fatura de Energia ─────────────────────────────────────────────────

def caso3_fatura():
    print("\n=== Caso 3: Documento com Layout Complexo (Fatura de Energia) ===")
    fatura_path = DATA_DIR / "Documento 2.jpg"
    if not fatura_path.exists():
        print(f"  Arquivo não encontrado: {fatura_path}")
        return

    mime, b64 = image_to_b64(fatura_path)

    prompt = """Você é um sistema de extração de dados de faturas de energia elétrica.
Analise a fatura na imagem e extraia todas as informações mantendo a organização original.

Retorne APENAS o JSON abaixo, sem texto adicional. Preencha todos os campos encontrados.
Se um campo não estiver presente, use null:
{
  "dados_cliente": {
    "nome": "",
    "cpf_cnpj": "",
    "endereco": "",
    "numero_instalacao": "",
    "numero_cliente": ""
  },
  "dados_fatura": {
    "mes_referencia": "",
    "data_vencimento": "",
    "data_emissao": "",
    "valor_total": "",
    "codigo_barras": ""
  },
  "consumo": {
    "consumo_kwh": "",
    "leitura_anterior": "",
    "leitura_atual": "",
    "media_diaria_kwh": ""
  },
  "composicao_valores": [],
  "informacoes_adicionais": {}
}"""

    parts = [{"mime_type": mime, "data": b64}]
    print("  Enviando para Gemini...")
    start = time.time()
    raw = call_gemini(parts, prompt)
    elapsed = time.time() - start
    print(f"  Tempo de resposta: {elapsed:.2f}s")

    raw_clean = raw.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        result = json.loads(raw_clean)
    except json.JSONDecodeError:
        result = {"raw": raw}

    save_output("caso3_fatura", result)
    print("  Dados extraídos:")
    print(json.dumps(result, ensure_ascii=False, indent=2)[:500] + "...")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("POC - Extração de Documentos com Gemini 2.5 Flash")
    print(f"Modelo: {MODEL}")
    print(f"Diretório de dados: {DATA_DIR}")
    print(f"Diretório de saída: {OUTPUT_DIR}")

    caso1_cnh()
    caso2_paper()
    caso3_fatura()

    print("\n=== POC concluída. Resultados em outputs/ ===")
