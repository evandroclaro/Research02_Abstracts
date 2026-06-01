
import re
import json
import time
import bibtexparser
import pandas as pd
from openai import OpenAI
from tqdm import tqdm


API_KEY     = "COLOCAR A CHAVE"
BASE_URL    = "https://api.deepseek.com"
MODELO      = "deepseek-chat"
TEMPERATURE = 0.05
TOP_P       = 0.9
MAX_RETRIES = 3
DELAY       = 1.0

BIB_MAIS  = "maiscitados_scopus_export_Jun 1-2026_54f5fbf9-5a85-42c7-b8a8-1d0d006f9f92.bib"
BIB_MENOS = "menoscitados_scopus_export_Jun 1-2026_e084d877-eeb5-4e1d-9308-51a23780ff63.bib"
CSV_MAIS  = "mais_citados_avaliados.csv"
CSV_MENOS = "menos_citados_avaliados.csv"
CSV_UNIF  = "dataset_unificado.csv"
CSV_ERR   = "erros_pipeline.csv"

#PROMPT (manter para a análise ficar integral)
PROMPT = r"""
Você é um avaliador científico especializado em comunicação científica,
semiótica e ontologia da informação.

Sua tarefa é avaliar EXCLUSIVAMENTE O RESUMO (abstract) do artigo
científico fornecido, aplicando o instrumento semiótico-ontológico
de avaliação de qualidade comunicacional de resumos científicos.

==========================================================
INSTRUMENTO — 5 DIMENSÕES — 27 ITENS — ESCALA 0 / 1 / 2
==========================================================

Para cada item atribua:
0 = Ausente
1 = Parcial
2 = Completo

-----------------------------------------------------
DIMENSÃO 1 — COMPLETUDE ONTOLÓGICA (CO) — 8 itens
-----------------------------------------------------

CO-1  Contextualização Teórica
Assertiva: O resumo apresenta explicitamente o contexto ou a fundamentação
teórica do estudo, situando o problema de pesquisa no estado da arte da área.
0: Nenhuma informação sobre contexto, problema investigado ou fundamentação teórica.
   O leitor não identifica a área temática nem o gap científico endereçado.
1: Menciona superficialmente a área ou o contexto, sem delimitar o problema de
   pesquisa nem indicar a justificativa teórica ou empírica da investigação.
2: Apresenta de forma clara o contexto teórico ou empírico, identifica o problema
   e situa a investigação no estado do conhecimento, permitindo compreensão integral
   da relevância do trabalho apenas pelo resumo.

CO-2  Enunciação dos Objetivos
Assertiva: O resumo enuncia de forma clara, precisa e verificável o(s) objetivo(s)
ou a(s) pergunta(s) de pesquisa que orientaram o estudo.
0: Nenhum objetivo, hipótese ou pergunta de pesquisa é enunciado.
1: Menciona de forma vaga ou implícita o propósito do estudo, sem objetivos
   específicos, mensuráveis ou verificáveis.
2: Enuncia explicitamente o(s) objetivo(s) ou a(s) pergunta(s) de forma clara,
   específica e verificável, permitindo identificar com precisão o que o estudo
   investigou e qual era sua finalidade.

CO-3  Descrição Metodológica
Assertiva: O resumo descreve o desenho do estudo, os procedimentos metodológicos
adotados e os instrumentos ou técnicas utilizados na coleta e análise dos dados,
com detalhamento suficiente para avaliação da validade.
0: Nenhuma informação sobre método, desenho, procedimentos de coleta ou
   instrumentos de análise.
1: Menciona o método ou o desenho em termos gerais (ex: "estudo qualitativo")
   sem descrever procedimentos específicos, instrumentos ou técnicas de análise.
2: Descreve o desenho, os principais procedimentos metodológicos e os instrumentos
   de coleta e análise com nível de detalhe suficiente para avaliação da adequação
   do método aos objetivos e estimativa do nível de evidência.

CO-4  Tamanho Amostral
Assertiva: O resumo informa o tamanho amostral (n) dos participantes, documentos,
casos ou unidades de análise incluídos no estudo.
0: Nenhum dado sobre tamanho da amostra ou número de unidades de análise.
1: Fornece informação amostral imprecisa ou incompleta (ex: menciona apenas um
   grupo ou usa termos vagos como "amostra representativa") sem especificar n.
2: Informa explicitamente e com precisão o tamanho total da amostra (n) e, quando
   pertinente, o tamanho dos subgrupos ou grupos de comparação.

CO-5  Especificidade dos Resultados
Assertiva: O resumo apresenta os principais resultados do estudo com indicadores
quantitativos ou qualitativos específicos, evitando formulações genéricas que
impeçam a avaliação da magnitude e da direção dos achados.
0: Nenhum resultado é apresentado, ou limita-se a enunciar que "resultados serão
   apresentados", sem fornecer nenhum dado concreto.
1: Menciona os resultados de forma genérica (ex: "foram encontradas diferenças
   significativas") sem especificar valores numéricos, tamanhos de efeito, IC95%
   ou a direção dos achados.
2: Apresenta os principais resultados com indicadores específicos — valores de p,
   tamanhos de efeito, IC95%, médias, proporções ou categorias analíticas centrais.

CO-6  Adequação das Conclusões
Assertiva: O resumo enuncia conclusões que respondem diretamente aos objetivos
declarados, são proporcionais às evidências apresentadas e não contêm especulações
ou afirmações que extrapolem o escopo do estudo.
0: Nenhuma conclusão é apresentada, ou o resumo encerra com mera descrição dos
   resultados sem síntese do significado dos achados.
1: Apresenta conclusões parcialmente coerentes com objetivos e resultados, mas com
   ao menos uma falha: extrapolação do escopo, especulação não sustentada, não
   resposta a todos os objetivos ou repetição literal dos resultados.
2: Apresenta conclusões claras, diretamente vinculadas aos objetivos e proporcionais
   às evidências, sem especulações ou afirmações que excedam o que os dados permitem
   inferir.

CO-7  Localização do Estudo
Assertiva: O resumo indica o contexto geográfico, institucional ou populacional no
qual o estudo foi conduzido, quando essa informação for relevante para a interpretação
e a generalização dos achados.
0: Nenhuma informação sobre o local, contexto institucional ou população específica
   do estudo.
1: Fornece informação contextual insuficiente ou excessivamente genérica (ex: apenas
   o país ou tipo de instituição) sem especificar o contexto relevante.
2: Indica com clareza o contexto geográfico, institucional ou populacional — ou
   justifica explicitamente por que essa informação não é relevante.

CO-8  Declaração das Limitações
Assertiva: O resumo menciona as principais limitações metodológicas ou contextuais
do estudo que condicionam a interpretação dos resultados e a generalização dos achados.
0: Nenhuma limitação é mencionada. Os achados são apresentados como definitivos e
   plenamente generalizáveis.
1: Reconhece genericamente a existência de limitações sem identificá-las
   especificamente (ex: "o estudo apresenta limitações que devem ser consideradas").
2: Identifica explicitamente as principais limitações — metodológicas, amostrais,
   contextuais ou temporais.

-----------------------------------------------------
DIMENSÃO 2 — COERÊNCIA SEMIÓTICA INTERNA (CS) — 5 itens
-----------------------------------------------------

CS-1  Sequência Estrutural IMRAD
Assertiva: A sequência dos elementos no resumo respeita a estrutura lógica do
formato IMRAD (Introdução/contexto → Métodos → Resultados → Discussão/Conclusão),
sem inversões ou deslocamentos que comprometam a progressão temática do texto.
0: Nenhuma organização sequencial reconhecível: elementos apresentados de forma
   aleatória ou invertida.
1: Segue parcialmente a estrutura IMRAD, com ao menos dois elementos em sequência
   lógica, mas com deslocamentos ou inversões em uma ou mais seções.
2: Segue consistentemente a estrutura IMRAD ou variação formalmente equivalente
   exigida pelo periódico, com elementos em sequência lógica.

CS-2  Ausência de Redundância
Assertiva: O resumo não apresenta repetições redundantes de informações entre suas
diferentes seções, sendo cada elemento informativo apresentado uma única vez no
local estruturalmente adequado.
0: Apresenta repetições substantivas de dados, afirmações ou conclusões em mais de
   uma seção, com o mesmo conteúdo duplicado em locais distintos.
1: Apresenta redundâncias pontuais — repetição de uma ou duas informações específicas
   em seções distintas — sem comprometer fundamentalmente a inteligibilidade.
2: Não apresenta repetições redundantes: cada informação é apresentada uma única vez
   no local adequado.

CS-3  Ausência de Spin
Assertiva: O resumo não inclui afirmações, interpretações ou conclusões que extrapolam
o que os dados efetivamente demonstram, não apresentando "spin" — comunicação de
benefício, eficácia ou impacto não sustentados pelos resultados reportados.
0: Apresenta spin evidente: conclusões vão claramente além dos dados, atribuindo
   eficácia, causalidade ou generalização não sustentadas, ou resultados não
   significativos descritos como "tendência promissora".
1: Apresenta spin leve ou moderado: conclusões levemente inflacionadas em relação
   às evidências, sem contradição explícita com os dados.
2: Não apresenta spin: conclusões estritamente proporcionais às evidências, com
   linguagem epistemicamente adequada ao nível de evidência produzido.

CS-4  Segregação Funcional das Seções
Assertiva: A seção de resultados do resumo apresenta exclusivamente os achados do
estudo, sem inclusão de interpretações ou especulações; e a seção de discussão/conclusão
não introduz dados novos não mencionados nos resultados.
0: Contaminação grave entre seções: resultados contêm interpretações ou conclusões,
   e/ou a discussão/conclusão introduz dados novos não mencionados anteriormente.
1: Contaminação pontual entre seções: um ou dois elementos de uma seção estão
   deslocados para outra, sem comprometer fundamentalmente a distinção.
2: Mantém fronteiras funcionais claras: resultados como achados factuais sem
   interpretação; discussão/conclusão interpreta sem introduzir dados novos.

CS-5  Autossuficiência Textual
Assertiva: O resumo é compreensível e interpretável de forma independente, sem exigir
do leitor o acesso ao texto integral, a conhecimentos prévios não declarados no próprio
resumo ou a informações externas para que seus elementos centrais sejam compreendidos.
0: O resumo é incompreensível sem acesso ao texto integral: remete a tabelas, figuras
   ou seções não reproduzidas; utiliza termos, siglas ou conceitos sem nenhuma
   contextualização; ou omite elementos centrais que impedem a compreensão do que foi
   investigado, como e com que resultado.
1: O resumo é parcialmente autossuficiente: a maior parte do conteúdo é compreensível
   de forma independente, mas um ou mais elementos centrais exigem conhecimento externo
   ao resumo para serem plenamente interpretados.
2: O resumo é plenamente autossuficiente: todos os seus elementos — contexto, objetivos,
   método, resultados e conclusões — são compreensíveis de forma independente.

-----------------------------------------------------
DIMENSÃO 3 — ADEQUAÇÃO PARADIGMÁTICA E LINGUÍSTICA (AP) — 5 itens
-----------------------------------------------------

AP-1  Clareza e Objetividade Lexical
Assertiva: O resumo utiliza linguagem clara e objetiva, evitando jargão excessivo não
contextualizado, termos ambíguos ou construções sintáticas que dificultem a compreensão
por leitores com formação científica adjacente à área do estudo.
0: Redigido de forma obscura ou excessivamente técnica, com jargão especializado não
   contextualizado que torna o texto incompreensível para leitores sem formação
   específica na área.
1: Linguagem parcialmente acessível, com passagens claras intercaladas por trechos de
   jargão não contextualizado ou construções complexas que dificultam a compreensão
   de partes relevantes.
2: Redigido em linguagem clara, objetiva e adequada ao público-alvo, com jargão técnico
   devidamente contextualizado ou expandido.

AP-2  Expansão de Abreviações
Assertiva: Todas as abreviações, siglas e acrônimos utilizados no resumo são apresentados
com sua forma expandida completa na primeira ocorrência, seguida da forma abreviada
entre parênteses.
0: Utiliza abreviações sem apresentar a forma expandida em nenhum momento.
1: Expande algumas abreviações na primeira ocorrência, mas omite a expansão de outras.
2: Expande integralmente todas as abreviações, siglas e acrônimos na primeira ocorrência,
   utilizando apenas a forma abreviada nas ocorrências subsequentes.

AP-3  Correção Linguística
Assertiva: O resumo não contém erros gramaticais, ortográficos, de concordância nominal
ou verbal, de regência ou de pontuação que comprometam a inteligibilidade do texto ou
reduzam sua credibilidade científica.
0: Apresenta erros linguísticos graves e frequentes que comprometem a inteligibilidade
   de partes relevantes do texto.
1: Apresenta erros linguísticos pontuais — um ou dois erros isolados — que não
   comprometem fundamentalmente a inteligibilidade, mas evidenciam falta de revisão.
2: Não apresenta erros gramaticais, ortográficos, de concordância, de regência ou de
   pontuação; redigido em conformidade com as normas da língua em que foi escrito.

AP-4  Consistência Título-Resumo
Assertiva: O título do artigo é informativo, preciso e plenamente consistente com o
conteúdo do resumo, sem extrapolações, omissões relevantes ou formulações que induzam
o leitor a expectativas não correspondidas pelo conteúdo do trabalho.
0: O título é inconsistente com o resumo: promete resultados, abordagens ou conclusões
   não sustentados; ou é tão vago que não permite identificar o tema central.
1: O título é parcialmente consistente: informa o tema central, mas omite elementos
   relevantes ou é levemente inflacionado em relação ao que os resultados demonstram.
2: Plenamente informativo, preciso e consistente com o resumo: identifica claramente
   o tema, a abordagem e o âmbito do estudo, sem extrapolações nem omissões.

AP-5  Representatividade das Palavras-Chave
Assertiva: As palavras-chave selecionadas são representativas dos conceitos centrais do
estudo — incluindo o tema, a metodologia, a população e a área de aplicação — e são
adequadas para recuperação do artigo nos principais sistemas de indexação da área.
0: Palavras-chave ausentes, genéricas demais para distinguir o artigo de outros trabalhos,
   ou completamente inadequadas para representar os conceitos centrais do estudo.
1: Representam parcialmente os conceitos centrais — cobrindo o tema principal, mas
   omitindo dimensões relevantes como metodologia, população ou área de aplicação.
2: Plenamente representativas dos conceitos centrais, cobrindo adequadamente o tema,
   a abordagem metodológica, a população e a área de aplicação.

-----------------------------------------------------
DIMENSÃO 4 — REPRESENTATIVIDADE COMUNICACIONAL (RC) — 5 itens
-----------------------------------------------------

RC-1  Proporcionalidade Representacional
Assertiva: O resumo representa proporcionalmente as diferentes seções do artigo
(Introdução/contexto, Métodos, Resultados e Discussão/Conclusão), sem sub-representação
sistemática de nenhuma dimensão investigativa central do estudo.
0: Desequilíbrio grave: uma ou mais seções completamente ausentes ou representadas por
   apenas uma frase genérica, enquanto outras ocupam a maior parte do espaço disponível.
1: Desequilíbrio moderado: todas as seções estão presentes, mas com proporções que
   privilegiam contextualização e conclusões em detrimento da descrição metodológica
   e dos resultados específicos.
2: Proporção equilibrada entre as seções, dedicando espaço adequado à contextualização,
   à descrição metodológica, à apresentação dos resultados e às conclusões.

RC-2  Foco no Desfecho Primário
Assertiva: O resumo foca nos objetivos primários e nos desfechos principais do estudo,
sem deslocar a narrativa para resultados secundários ou análises exploratórias como forma
de compensar a não significância estatística ou a limitação dos achados primários.
0: Deslocamento explícito do foco: menciona o desfecho primário apenas brevemente ou
   não o menciona, concentrando-se em resultados secundários ou análises exploratórias.
1: Menciona o desfecho primário, mas não o distingue claramente dos desfechos secundários
   ou lhe confere menos destaque do que o conferido a resultados secundários mais favoráveis.
2: Apresenta o desfecho primário como elemento central da narrativa dos resultados,
   distinguindo-o dos secundários quando pertinente.

RC-3  Identificação do Desenho do Estudo
Assertiva: O resumo identifica explicitamente o desenho metodológico do estudo (ensaio
clínico randomizado, estudo de coorte, pesquisa qualitativa, revisão sistemática etc.)
de forma que o leitor possa avaliar o nível de evidência produzido pela investigação.
0: Não identifica o desenho do estudo em nenhum momento.
1: Fornece informações que permitem inferir o desenho (ex: menciona "grupo controle"
   ou "entrevistas semiestruturadas"), sem nomear explicitamente o tipo de estudo.
2: Identifica explicitamente o desenho do estudo com a nomenclatura metodológica precisa.

RC-4  Proporcionalidade das Conclusões às Evidências
Assertiva: As conclusões apresentadas no resumo são estritamente proporcionais ao nível
de evidência produzido pelo desenho do estudo, ao tamanho amostral disponível e à
magnitude estatística e clínica dos resultados reportados.
0: Conclusões claramente desproporcionais: afirmam causalidade onde o desenho permite
   apenas associação; generalizam para populações não investigadas; ou atribuem
   significância clínica a diferenças estatisticamente não significativas.
1: Conclusões levemente desproporcionais: linguagem levemente inflacionada ou
   generalização além do contexto investigado sem a devida ressalva.
2: Conclusões estritamente proporcionais às evidências, com linguagem epistemicamente
   adequada ao tipo de estudo e ao nível de evidência disponível.

RC-5  Completude dos Indicadores Quantitativos
Assertiva: O resumo reporta explicitamente os principais indicadores quantitativos
pertinentes ao tipo de estudo — incluindo, conforme aplicável, médias, desvios-padrão,
proporções, valores de p, tamanhos de efeito, razões de chances, riscos relativos e
IC95% — com precisão numérica suficiente para avaliação crítica dos achados.
0: Nenhum indicador quantitativo específico é reportado. Os resultados são apresentados
   exclusivamente em termos qualitativos gerais.
1: Reporta alguns indicadores quantitativos relevantes, mas com informação numérica
   insuficiente para avaliação completa da magnitude, da precisão e da relevância.
2: Reporta os principais indicadores quantitativos pertinentes ao tipo de estudo com
   precisão numérica adequada.

-----------------------------------------------------
DIMENSÃO 5 — ADEQUAÇÃO ÀS NORMAS EDITORIAIS E FORMAIS (NE) — 4 itens
-----------------------------------------------------

NE-1  Conformidade com o Limite de Palavras
Assertiva: O resumo respeita integralmente o limite de palavras estipulado pelo
periódico ou evento científico ao qual o trabalho foi submetido, sem exceder nem
subutilizar de forma substancial o espaço disponível.
0: Resumo claramente muito curto (menos de 50 palavras) ou muito longo (mais de 500
   palavras), indicando inadequação formal grave.
1: Resumo com extensão limítrofe: entre 50 e 99 palavras ou entre 401 e 500 palavras,
   sugerindo sub-aproveitamento do espaço ou possível excesso em relação ao padrão
   convencional de 150 a 300 palavras.
2: Resumo com extensão adequada: entre 100 e 400 palavras, compatível com o padrão
   convencional de periódicos científicos internacionais.

NE-2  Ausência de Citações Internas
Assertiva: O resumo não contém citações bibliográficas internas, referências a autores
específicos ou remissões ao aparato intertextual do artigo, operando como texto
autossuficiente e independente.
0: Contém uma ou mais citações bibliográficas internas, referências a autores ou
   remissões ao aparato intertextual do artigo.
1: Este item não admite gradação parcial. Use 0 se houver qualquer citação, ou 2 se
   não houver nenhuma.
2: Não contém citações bibliográficas internas nem remissões ao aparato intertextual,
   operando como texto plenamente autossuficiente.

NE-3  Conformidade com o Formato Estrutural
Assertiva: O resumo segue o formato estrutural — estruturado com subcabeçalhos ou não
estruturado em parágrafo único — adequado ao tipo de estudo e ao padrão do periódico
científico de publicação.
0: O resumo apresenta organização estrutural completamente inadequada ao tipo de estudo:
   ausência total de organização lógica ou uso de formato incompatível com qualquer
   padrão editorial reconhecível.
1: O resumo segue parcialmente um formato estrutural reconhecível, mas com organização
   inconsistente — seções desorganizadas, mistura incoerente de formato estruturado e
   não estruturado, ou omissão de componentes centrais do formato adotado.
2: O resumo segue consistentemente um formato estrutural reconhecível e adequado ao
   tipo de estudo — parágrafo único bem organizado ou resumo estruturado com
   subcabeçalhos claros e coerentes.

NE-4  Elaboração Posterior ao Artigo
Assertiva: O resumo foi elaborado após a conclusão do artigo completo, garantindo que
todas as informações nele apresentadas correspondam ao conteúdo definitivo do texto
integral, sem evidências de desconexão entre o que o resumo anuncia e o que o artigo
efetivamente contém.
0: O resumo apresenta evidências claras de desconexão com o artigo completo: anuncia
   análises, dados ou conclusões que contradizem ou diferem substancialmente do que é
   reportado no corpo do texto disponível nos metadados.
1: O resumo apresenta pequenas inconsistências que sugerem atualização incompleta:
   detalhes menores diferem entre o resumo e os metadados disponíveis do artigo.
2: O resumo é plenamente consistente com os metadados disponíveis do artigo (título,
   palavras-chave, área), sem evidências de desconexão entre o anunciado e o realizado.

==========================================================
CLASSIFICAÇÃO DE ÁREA TEMÁTICA
==========================================================

Com base nas palavras-chave do artigo E no conteúdo do resumo, classifique o artigo
em UMA das seguintes áreas principais. Se nenhuma se aplicar com clareza, crie uma
subcategoria mais específica dentro da área mais próxima.

Áreas de referência:
- Saúde e Ciências Biomédicas
- Educação e Formação Docente
- Ciências Exatas, Naturais e Tecnológicas
- Ciências Humanas e Filosofia
- Ciências Sociais Aplicadas e Economia
- Meio Ambiente e Sustentabilidade
- Multidisciplinar

Retorne a área como string no campo "area_tematica".

==========================================================
CLASSIFICAÇÃO DE LÍNGUA
==========================================================

Detecte a língua predominante do resumo.
Retorne: "portugues" | "ingles" | "espanhol" | "outro"

==========================================================
REGIÃO BRASILEIRA
==========================================================

Com base na afiliação principal fornecida nos metadados, infira a região brasileira.
Retorne: "Norte" | "Nordeste" | "Centro-Oeste" | "Sudeste" | "Sul" | "Internacional" | "Nao_identificado"

==========================================================
JUSTIFICATIVAS
==========================================================

Para cada dimensão, forneça uma justificativa curta (1-2 frases) explicando os
principais pontos positivos e negativos observados.

==========================================================
FLAGS ESPECIAIS
==========================================================

spin_detectado: true se CS-3 = 0 ou CS-3 = 1
autossuficiencia_deficitaria: true se CS-5 = 0 ou CS-5 = 1
deficit_ontologico_grave: true se score_CO < 8 (menos de 50% da dimensão CO)

==========================================================
RETORNAR APENAS JSON VÁLIDO — SEM TEXTO ADICIONAL
==========================================================

{
  "titulo_detectado": "",
  "lingua": "",
  "area_tematica": "",
  "regiao_brasileira": "",

  "CO_1": 0, "CO_2": 0, "CO_3": 0, "CO_4": 0,
  "CO_5": 0, "CO_6": 0, "CO_7": 0, "CO_8": 0,
  "CS_1": 0, "CS_2": 0, "CS_3": 0, "CS_4": 0, "CS_5": 0,
  "AP_1": 0, "AP_2": 0, "AP_3": 0, "AP_4": 0, "AP_5": 0,
  "RC_1": 0, "RC_2": 0, "RC_3": 0, "RC_4": 0, "RC_5": 0,
  "NE_1": 0, "NE_2": 0, "NE_3": 0, "NE_4": 0,

  "score_CO": 0,
  "score_CS": 0,
  "score_AP": 0,
  "score_RC": 0,
  "score_NE": 0,
  "score_total": 0,

  "spin_detectado": false,
  "autossuficiencia_deficitaria": false,
  "deficit_ontologico_grave": false,

  "justificativa_CO": "",
  "justificativa_CS": "",
  "justificativa_AP": "",
  "justificativa_RC": "",
  "justificativa_NE": ""
}

==========================================================
METADADOS DO ARTIGO PARA AVALIAÇÃO
==========================================================

TÍTULO: {{TITULO}}
PALAVRAS-CHAVE: {{KEYWORDS}}
AFILIAÇÃO PRINCIPAL: {{AFILIACAO}}
LÍNGUA DECLARADA: {{LINGUA}}

RESUMO COMPLETO (avalie exclusivamente este texto):
{{ABSTRACT}}
"""

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=180.0)


def extrair_citacoes(note: str) -> int:
    """Extrai número de citações do campo note do .bib"""
    if not note:
        return 0
    match = re.search(r"Cited by:\s*(\d+)", note, re.IGNORECASE)
    return int(match.group(1)) if match else 0


def carregar_bib(caminho: str) -> list[dict]:
    """Carrega e parseia arquivo .bib, retorna lista de entradas"""
    with open(caminho, encoding="utf-8") as f:
        bib = bibtexparser.load(f)
    return bib.entries


def montar_prompt(entry: dict) -> str:
    titulo    = entry.get("title", "NAO_INFORMADO")
    abstract  = entry.get("abstract", "")
    keywords  = entry.get("keywords", entry.get("author_keywords", "NAO_INFORMADO"))
    afiliacao = entry.get("affiliations", entry.get("affiliation", "NAO_INFORMADO"))
    lingua    = entry.get("language", "NAO_INFORMADO")

    return (PROMPT
            .replace("{{TITULO}}",    titulo)
            .replace("{{KEYWORDS}}", keywords)
            .replace("{{AFILIACAO}}", afiliacao)
            .replace("{{LINGUA}}",   lingua)
            .replace("{{ABSTRACT}}", abstract))


def limpar_json(texto: str) -> str:
    texto = texto.strip()
    texto = re.sub(r"^```json\s*", "", texto)
    texto = re.sub(r"^```\s*",     "", texto)
    texto = re.sub(r"\s*```$",     "", texto)
    return texto.strip()


def avaliar_resumo(entry: dict) -> dict:
    """Envia resumo à DeepSeek e retorna dict com scores"""
    prompt = montar_prompt(entry)

    for tentativa in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=MODELO,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Você é um avaliador científico rigoroso especializado em "
                            "comunicação científica e semiótica. "
                            "Retorne APENAS JSON válido, sem texto adicional."
                        )
                    },
                    {"role": "user", "content": prompt}
                ]
            )
            dados = json.loads(limpar_json(resp.choices[0].message.content))
            return dados

        except Exception as e:
            print(f"\n  Tentativa {tentativa + 1}/{MAX_RETRIES} falhou: {e}")
            if tentativa < MAX_RETRIES - 1:
                time.sleep(5)

    return {"erro_pipeline": "FALHA_DEEPSEEK"}


def enriquecer(resultado: dict, entry: dict, grupo: str) -> dict:
    """Adiciona metadados do .bib ao resultado retornado pela IA"""
    resultado["grupo"]         = grupo
    resultado["doi"]           = entry.get("doi", "")
    resultado["journal"]       = entry.get("journal", "")
    resultado["year"]          = entry.get("year", "")
    resultado["autores_bib"]   = entry.get("author", "")
    resultado["citacoes"]      = extrair_citacoes(entry.get("note", ""))
    resultado["titulo_bib"]    = entry.get("title", "")
    resultado["keywords_bib"]  = entry.get("keywords",
                                  entry.get("author_keywords", ""))
    resultado["afiliacao_bib"] = entry.get("affiliations",
                                  entry.get("affiliation", ""))
    resultado["lingua_bib"]    = entry.get("language", "")

    itens_CO = ["CO_1","CO_2","CO_3","CO_4","CO_5","CO_6","CO_7","CO_8"]
    itens_CS = ["CS_1","CS_2","CS_3","CS_4","CS_5"]
    itens_AP = ["AP_1","AP_2","AP_3","AP_4","AP_5"]
    itens_RC = ["RC_1","RC_2","RC_3","RC_4","RC_5"]
    itens_NE = ["NE_1","NE_2","NE_3","NE_4"]

    def soma(itens):
        return sum(resultado.get(i, 0) or 0 for i in itens)

    resultado["score_CO"]    = soma(itens_CO)
    resultado["score_CS"]    = soma(itens_CS)
    resultado["score_AP"]    = soma(itens_AP)
    resultado["score_RC"]    = soma(itens_RC)
    resultado["score_NE"]    = soma(itens_NE)
    resultado["score_total"] = (resultado["score_CO"] + resultado["score_CS"] +
                                resultado["score_AP"] + resultado["score_RC"] +
                                resultado["score_NE"])

    resultado["pct_CO"] = round(resultado["score_CO"] / 16 * 100, 1)
    resultado["pct_CS"] = round(resultado["score_CS"] / 10 * 100, 1)
    resultado["pct_AP"] = round(resultado["score_AP"] / 10 * 100, 1)
    resultado["pct_RC"] = round(resultado["score_RC"] / 10 * 100, 1)
    resultado["pct_NE"] = round(resultado["score_NE"] /  8 * 100, 1)
    resultado["pct_total"] = round(resultado["score_total"] / 54 * 100, 1)

    
    t = resultado["score_total"]
    if   t >= 46: resultado["classificacao"] = "Excelente"
    elif t >= 38: resultado["classificacao"] = "Adequado"
    elif t >= 27: resultado["classificacao"] = "Parcialmente Adequado"
    else:         resultado["classificacao"] = "Inadequado"

    return resultado


def ordenar_colunas(df: pd.DataFrame) -> pd.DataFrame:
    """Coloca colunas em ordem lógica para leitura"""
    prioritarias = [
        "grupo", "titulo_bib", "doi", "journal", "year",
        "citacoes", "lingua", "lingua_bib", "area_tematica",
        "regiao_brasileira", "afiliacao_bib", "autores_bib",
        "CO_1","CO_2","CO_3","CO_4","CO_5","CO_6","CO_7","CO_8",
        "score_CO","pct_CO",
        "CS_1","CS_2","CS_3","CS_4","CS_5",
        "score_CS","pct_CS",
        "AP_1","AP_2","AP_3","AP_4","AP_5",
        "score_AP","pct_AP",
        "RC_1","RC_2","RC_3","RC_4","RC_5",
        "score_RC","pct_RC",
        "NE_1","NE_2","NE_3","NE_4",
        "score_NE","pct_NE",
        "score_total","pct_total","classificacao",
        "spin_detectado","autossuficiencia_deficitaria","deficit_ontologico_grave",
        "justificativa_CO","justificativa_CS","justificativa_AP",
        "justificativa_RC","justificativa_NE",
        "keywords_bib","titulo_detectado"
    ]
    existentes = [c for c in prioritarias if c in df.columns]
    restantes  = [c for c in df.columns   if c not in existentes]
    return df[existentes + restantes]


def salvar(lista: list, caminho: str):
    df = ordenar_colunas(pd.DataFrame(lista))
    df.to_csv(caminho, index=False, encoding="utf-8-sig")


def processar_grupo(caminho_bib: str,
                    grupo: str,
                    csv_saida: str) -> list[dict]:
    """Processa o .bib completo e salva CSV ++"""
    entries   = carregar_bib(caminho_bib)
    resultados = []
    erros      = []

    print(f"\n{'='*55}")
    print(f"GRUPO: {grupo.upper()}")
    print(f"Arquivo: {caminho_bib}  |  Total: {len(entries)} artigos")
    print(f"{'='*55}")

    for entry in tqdm(entries, desc=f"  {grupo}"):
        abstract = entry.get("abstract", "").strip()

        if not abstract:
            erros.append({
                "grupo": grupo,
                "doi":   entry.get("doi",""),
                "titulo": entry.get("title",""),
                "erro":  "ABSTRACT_AUSENTE"
            })
            print(f"\n  SEM ABSTRACT: {entry.get('title','')[:60]}")
            continue

        resultado_ia = avaliar_resumo(entry)

        if "erro_pipeline" in resultado_ia:
            erros.append({
                "grupo": grupo,
                "doi":   entry.get("doi",""),
                "titulo": entry.get("title",""),
                "erro":  resultado_ia["erro_pipeline"]
            })
            print(f"\n  ERRO API: {entry.get('title','')[:60]}")
            continue

        registro = enriquecer(resultado_ia, entry, grupo)
        resultados.append(registro)
        salvar(resultados, csv_saida)   # incremental

        time.sleep(DELAY)

    if erros:
        df_err = pd.DataFrame(erros)
        df_err.to_csv(CSV_ERR, mode="a",
                      header=not __import__("os").path.exists(CSV_ERR),
                      index=False, encoding="utf-8-sig")

    print(f"\n  OK: {len(resultados)} | Erros: {len(erros)}")
    return resultados


def main():
    print("\n" + "="*55)
    print("PIPELINE SEMIÓTICA — AVALIAÇÃO DE RESUMOS DA SCOPPus")
    print("Instrumento CO/CS/AP/RC/NE — 27 itens — escala 0-1-2")
    print("="*55)

    mais   = processar_grupo(BIB_MAIS,  "mais_citados",  CSV_MAIS)
    menos  = processar_grupo(BIB_MENOS, "menos_citados", CSV_MENOS)

    todos = mais + menos
    if todos:
        salvar(todos, CSV_UNIF)

    print("\n" + "="*55)
    print("PIPELINE CONCLUÍDA")
    print(f"  Mais citados avaliados : {len(mais)}")
    print(f"  Menos citados avaliados: {len(menos)}")
    print(f"  Dataset unificado      : {CSV_UNIF}")
    print(f"  Mais citados CSV       : {CSV_MAIS}")
    print(f"  Menos citados CSV      : {CSV_MENOS}")
    print(f"  Erros                  : {CSV_ERR}")
    print("="*55)


if __name__ == "__main__":
    main()