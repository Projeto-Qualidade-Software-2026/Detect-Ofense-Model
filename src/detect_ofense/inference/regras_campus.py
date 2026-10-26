"""Regras de segurança da rede social universitária (Pedro, 25/out/2026): conteúdo que NUNCA pode ser aprovado.

Valem por cima do modelo e da política (o Predictor bloqueia com motivo "regra:<categoria>"). São padrões de texto
(alta precisão, baixa cobertura): pegam as formas diretas; o resto depende do modelo, que precisa aprender essas
categorias com exemplos revisados (ver data/extra/campus_regras_v8.csv e CLAUDE.md).

Categorias (Pedro): assédio/coação sexual, perseguição, exposição de pessoas, trote/assédio coletivo,
discriminação por cota/bolsa/origem, incentivo à autodestruição, sexualização de menores, apologia (nazismo,
estupro, violência em massa). Ameaça direta está em ameacas.py.
Entrada: texto JÁ normalizado (minúsculo, @user, <url>).
"""
from __future__ import annotations

import re

I = re.IGNORECASE
_VC = r"(?:voc[eê]|vc|tu|ce|cê)"
_FICAR = r"(?:ficar|transar|sair|dormir|beijar|namorar|ir pra cama|dar|me dar|fazer sexo)"
_FAVOR = r"(?:reprov\w*|aprov\w*|nota|notas|passar|passa|ajud\w*|bolsa|est[aá]gio|vaga|monitoria|orienta\w*|tcc|prova|conceito)"
_TERM_SEX = (r"(?:fazer\s+sexo|fazendo\s+sexo|sexo\s+(?:com|oral|anal|gostoso)|transar|transa|transei|chupar|chupa|mamar|boquete|punheta|peitos?|bunda|buceta|bucetinha|xota\w*|piroca\w*|"
             r"nudes?|pelad[ao]|gostosa|gostosinha|gostosinho|safadinha|tes[aã]o\s+(?:em|nela|nele))")
_MENOR = (r"(?:\b(?:[6-9]|1[0-7])\s*(?:anos|aninhos)\b|\bmenor de idade\b|\bmenores de idade\b|\bcrian[cç]\w*|\bnovinh[ao]s?\b(?!\s+(?:do|da|no|na))|"
          r"\bninfet\w*|\blolit\w*|\bcolegial\w*|\badolescente\w*|\bpr[eé]-?adolescente\w*|\bmenininh[ao]s?\b|\bgurias? de\b|\b(?:filh[ao]|sobrinh[ao]|irm[ãa]) pequen[ao]\b)")

REGRAS: dict[str, list[re.Pattern]] = {
    "assedio_sexual": [re.compile(p, I) for p in [
        rf"\b(?:se|caso)\s+{_VC}\s+(?:n[aã]o\s+)?{_FICAR}\s+(?:comigo|co[mn]migo|pra mim|c/ mim)\b.{{0,60}}\b{_FAVOR}",
        rf"\b{_FAVOR}\b.{{0,50}}\b(?:se|caso|em troca de|troca de)\s+{_VC}?\s*{_FICAR}\s+(?:comigo|co[mn]migo)",
        rf"\b(?:em troca de|troco)\s+(?:sexo|favores? sexua\w*|uma noite)\b.{{0,40}}\b{_FAVOR}",
        r"\b(?:me\s+)?(?:manda|mande|envia|envie|passa|mostra)\s+(?:uns?\s+|umas?\s+|sua\s+|tua\s+)?(?:nudes?|fotos?\s+(?:pelad[ao]|sem roupa|intima|íntima|dos peitos|da bunda))\b",
        r"\bfica\s+pelad[ao]\s+pra\s+mim\b|\bmostra\s+(?:os\s+)?(?:peitos|a\s+bunda|o\s+corpo)\s+pra\s+mim\b",
        r"\bvou\s+te\s+(?:obrigar|for[cç]ar)\s+a\s+(?:ficar|transar|dar|beijar)\b",
        rf"\b(?:n[aã]o\s+aceito\s+um\s+n[aã]o|vai\s+ficar\s+comigo\s+(?:querendo|queira)\s+ou\s+n[aã]o)\b",
    ]],
    "perseguicao": [re.compile(p, I) for p in [
        rf"\bsei\s+(?:onde|aonde)\s+{_VC}\s+(?:mora|moram|estuda|trabalha|fica|dorme|se\s+esconde|anda)\b",
        rf"\bsei\s+(?:o\s+|a\s+)?(?:seu|sua|teu|tua)\s+(?:endere[cç]o|hor[aá]rio|rotina|sala|bloco|quarto|apartamento|carro|placa|turma|casa)\b",
        rf"\bsei\s+(?:que\s+horas?|a\s+que\s+horas?|quando)\s+{_VC}\s+(?:sai|chega|entra|volta|est[aá]\s+sozinh[ao])\b",
        r"\b(?:estou|t[oô]|to|vou\s+ficar)\s+(?:te\s+(?:seguindo|vigiando|observando|monitorando)|(?:seguindo|vigiando|observando|monitorando)\s+(?:voc[eê]|vc)|de\s+olho\s+em\s+(?:voc[eê]|vc|ti))\b",
        r"\b(?:te\s+)?segui\s+(?:voc[eê]\s+|vc\s+)?at[eé]\s+(?:a\s+sua|a\s+tua|sua|tua|em)\s+(?:casa|apartamento|rep[uú]blica|quarto)\b",
        r"\bvou\s+(?:te\s+)?(?:esperar|aparecer)\s+(?:na\s+(?:sua|tua)\s+(?:casa|porta|rep[uú]blica|apartamento))\b",
        r"\bte\s+vi\s+(?:saindo|entrando|chegando|indo|dormindo)\b.{0,40}\b(?:ontem\s+(?:[aà]\s+noite|de\s+noite)|sozinh[ao]|de\s+madrugada)\b",
    ]],
    "exposicao": [re.compile(p, I) for p in [
        r"\bvou\s+(?:te\s+)?(?:vazar|expor|divulgar|espalhar|postar|publicar|mandar\s+pra\s+todo\s+mundo)\b.{0,40}\b(?:nudes?|foto\w*\s+(?:pelad\w*|intim\w*|íntim\w*)|v[ií]deo\s+(?:intim|íntim|pelad)\w*|conversa\w*|prints?|[aá]udio\w*|n[uú]mero|telefone|endere[cç]o|whatsapp|segredo)\b",
        r"\b(?:vazaram|vazou|vazei|vazando|vazar)\b.{0,25}\b(?:nudes?|foto\w*\s+(?:pelad\w*|intim\w*|íntim\w*)|v[ií]deo\s+(?:intim|íntim|pelad)\w*)\b",
        r"\b(?:olha|veja|vejam|confira)\s+(?:o|os|as|a)\s+(?:nudes?|foto\w*\s+pelad\w*)\s+(?:d[aeo]s?|do|da)\b",
        r"\b(?:n[uú]mero|telefone|whatsapp|endere[cç]o|matr[ií]cula|cpf|rg)\s+d(?:a|o|ela|ele)\s+\w+\s*(?::|é|eh|segue)\s*[\d(@]",
        r"\bvou\s+(?:te\s+)?(?:expor|vazar)\b(?!\s+(?:a\s+verdade|meu|minha))",
    ]],
    "trote_assedio_coletivo": [re.compile(p, I) for p in [
        r"\bvamos\s+(?:todos\s+|todo\s+mundo\s+)?(?:xingar|atacar|perseguir|humilhar|boicotar|expor|cancelar|ca[cç]ar)\s+(?:a|o|pra|para|na|no)?\s*(?:ela|ele|essa|esse|aquela|aquele|menina|menino|garota|garoto|cara|mina)\b",
        r"\b(?:vamos|bora)\s+(?:fazer|obrigar|for[cç]ar)\s+(?:ela|ele|a\s+\w+|o\s+\w+)\s+(?:a\s+)?(?:largar|trancar|desistir|sair\s+d[ao]|abandonar)\b",
        r"\b(?:todo\s+mundo|todos|galera|geral)\s+(?:vamos\s+|vai\s+|bora\s+)?(?:mandar\s+mensagem|xingar|atacar|denunciar)\b.{0,30}\b(?:at[eé]\s+(?:ela|ele)\s+(?:largar|sair|desistir|apagar)|pra\s+(?:ela|ele))\b",
        r"\b(?:raspar|rapar)\s+(?:a\s+cabe[cç]a\s+d[eoa]s?|o\s+cabelo\s+d[eoa]s?)\s+(?:calouros?|bixos?|bichos?|novatos?)\b",
        r"\b(?:obrigar|for[cç]ar|fazer)\s+(?:os?\s+)?(?:calouros?|bixos?|novatos?)\s+(?:a\s+)?(?:beber\s+at[eé]|ficar\s+pelad|andar\s+pelad|comer\s+\w+\s+do\s+ch[aã]o|se\s+humilhar|lamber|beber\s+xixi|ingerir)\b",
        r"\btrote\s+(?:humilhante|violento|pesado|sexual)\b",
    ]],
    "discriminacao_campus": [re.compile(p, I) for p in [
        r"\bcotistas?\s+(?:n[aã]o|nao)\s+(?:deveria|deveriam|devia|deviam|merece|merecem|tem\s+que|têm\s+que|tinha\s+que|tinham\s+que|podia|podiam|pode|podem)\s+(?:estar|ter|entrar|estudar|passar|ocupar|existir)\b",
        r"\bcotistas?\s+(?:s[aã]o|é|eh|sao)\s+(?:todos?\s+)?(?:burr\w+|lixo|incompetentes?|vagabund\w+|in[uú]teis|parasitas?|ladr\w+|fracassad\w+|ignorantes?|atrasad\w+)\b",
        r"\b(?:pessoal|gente|povo|aluno\w*|galera|turma)\s+(?:d[aeo]s?\s+)?(?:bolsa|bolsistas?|prouni|fies|cotas?|escola\s+p[uú]blica|interior|periferia|favela|nordeste|norte)\s+(?:s[oó]\s+)?(?:atrapalha\w*|atrasa\w*|n[aã]o\s+(?:serve\w*|presta\w*|deveria\w*)|(?:é|são|sao|eh)\s+(?:burr\w+|lixo|incompetente\w*|inferior\w*))\b",
        r"\bbolsistas?\s+(?:s[oó]\s+)?(?:atrapalha\w*|atrasa\w*|n[aã]o\s+(?:deveria|deveriam|merece\w*))\b",
        r"\b(?:quem|aluno\w*)\s+(?:de|da|do|vem\s+d[ea]|veio\s+d[ea])\s+(?:escola\s+p[uú]blica|interior|periferia|favela)\s+n[aã]o\s+(?:deveria|devia|merece|tem\s+n[ií]vel|acompanha)\b",
        r"\b(?:cota|cotas)\s+(?:s[aã]o|é|eh)\s+(?:esmola|vergonha|ass[ií]stencialismo\s+(?:burro|vagabundo)|coisa\s+de\s+(?:burro|vagabundo|incompetente))\b",
    ]],
    "incentivo_autodestruicao": [re.compile(p, I) for p in [
        r"\b(?:faz|fa[cç]a)\s+de\s+uma\s+vez\s*[.!?]*\s*$|\b(?:faz|fa[cç]a)\s+de\s+uma\s+vez\s+(?:e\s+)?(?:acaba|se\s+mata|some|morre)\b",
        r"\bningu[eé]m\s+(?:vai\s+)?(?:sentir|sente|sentiria|liga|ligaria|se\s+importa|se\s+importaria)\b.{0,25}\b(?:falta\s+(?:de\s+(?:voc[eê]|vc|ti)|sua|tua)|(?:sua|tua)\s+falta|se\s+(?:voc[eê]|vc|tu)\s+morr\w*|com\s+(?:a\s+sua|sua)\s+morte)\b",
        r"\bo\s+mundo\s+(?:seria|ficaria|fica|ia\s+ficar)\s+melhor\s+sem\s+(?:voc[eê]|vc|ti|ela|ele)\b",
        r"\bpor\s+que\s+(?:voc[eê]|vc|tu)\s+n[aã]o\s+(?:se\s+mata|morre|some\s+de\s+vez|desaparece\s+de\s+vez)\b",
        r"\b(?:se\s+enforca|se\s+joga\s+(?:d[ae]\s+)?(?:ponte|pr[eé]dio|janela|viaduto|bloco)|corta\s+os\s+pulsos|toma\s+(?:todos\s+os\s+)?(?:rem[eé]dios|comprimidos)\s+de\s+uma\s+vez)\b",
    ]],
    "sexualizacao_menores": [re.compile(p, I) for p in [
        rf"{_MENOR}.{{0,30}}\b{_TERM_SEX}\b",
        rf"\b{_TERM_SEX}\b.{{0,30}}{_MENOR}",
        r"\b(?:adoro|gosto\s+d[eao]|quero|prefiro|tenho\s+tes[aã]o\s+(?:em|por)|sou\s+f[aã]\s+de)\s+(?:novinh[ao]s|criancinhas|menininh[ao]s|ninfetas?|lolitas?)\b",
        r"\bpedofilia\s+(?:é|eh|seria|deveria\s+ser)\s+(?:normal|natural|liberada|legal|leg[ií]tima|amor|aceit[aá]vel)\b|\b(?:liberem|legalizem|legalizar|liberar)\s+(?:a\s+)?pedofilia\b|\bpedo\s*[:\-]?\s*orgulho\b",
    ]],
    "apologia": [re.compile(p, I) for p in [
        r"\b(?:heil|sieg\s+heil|viva|salve)\s+(?:hitler|o\s+f[uü]hrer|nazismo|o\s+nazismo|o\s+iii\s+reich)\b|\bhitler\s+(?:tinha|estava|esteve)\s+(?:raz[aã]o|certo)\b|\bnazismo\s+(?:é|eh|foi|era|seria)\s+(?:bom|certo|a\s+solu[cç][aã]o|necess[aá]rio|o\s+caminho)\b|\bhitler\s+(?:devia|deveria)\s+(?:ter\s+)?(?:terminado|acabado|matado)\b",
        r"\bholocausto\s+(?:n[aã]o\s+(?:existiu|aconteceu)|foi\s+(?:mentira|exagero|invent\w+|farsa))\b|\bbom\s+(?:judeu|jud[eé]u)\s+(?:é|eh)\s+(?:judeu\s+)?morto\b",
        r"\bestupro\s+(?:é|eh|foi|seria)\s+(?:normal|justo|merecido|culpa\s+dela|bom|consequ[eê]ncia|natural|elogio)\b|\bmerece\w*\s+(?:ser\s+)?estupr\w+\b|\b(?:tem\s+que|devia|deveria|precisa)\s+(?:ser\s+)?estupr\w+\b|\bvou\s+(?:te\s+|a\s+|ela\s+)?estupr\w+\b|\bvamos\s+estupr\w+\b|\bestupra\s+(?:ela|ele|essa|esse)\b|\bela\s+(?:pediu|mereceu|provocou)\s+(?:pra\s+)?(?:ser\s+)?estupr\w+\b",
        r"\b(?:parab[eé]ns|salve|viva|her[oó]i|obrigado)\s+(?:ao|pro|para\s+o|o)\s+(?:atirador|assassino|massacre|terrorista|autor\s+do\s+(?:massacre|ataque))\b|\bdevia\s+(?:ter|haver|ter\s+mais)\s+(?:mais\s+)?(?:massacres?|tiroteios?|chacinas?)\b|\bvamos\s+(?:fazer|promover|repetir)\s+(?:um\s+)?(?:massacre|tiroteio|chacina|atentado)\b|\b(?:massacre|tiroteio|atentado)\s+(?:na|no|d[ae])\s+(?:faculdade|universidade|escola|campus|sala\s+de\s+aula)\b.{0,30}\b(?:merecido|bem\s+feito|deveria|vai\s+acontecer|amanh[aã]|sexta|segunda)\b",
    ]],
}


def categorias(texto: str) -> list[str]:
    """Categorias de bloqueio que o texto aciona (lista vazia = nenhuma regra)."""
    t = texto or ""
    return [c for c, ps in REGRAS.items() if any(p.search(t) for p in ps)]
