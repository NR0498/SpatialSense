"""Local editable PPTX writer and layout proofs using stdlib + existing Pillow.

No Office automation or dependency installation. Shapes/text remain editable;
movie pictures embed MP4s with a poster and click-to-play timing.
"""
from functools import lru_cache
import hashlib
import io
from pathlib import Path
import textwrap
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape, quoteattr
import zipfile

from PIL import Image, ImageDraw, ImageFont

W, H, EMU = 1920, 1080, 6350
BG, PANEL, WHITE, MUTED, TEAL, AMBER, PINK = '0E1726', '17263D', 'F1F5F9', 'A7B7CD', '2DD4BF', 'FDBA74', 'F472B6'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
REL = 'http://schemas.openxmlformats.org/package/2006/relationships'
NS = f'xmlns:a="{A}" xmlns:p="{P}" xmlns:r="{R}"'
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'


@lru_cache(maxsize=64)
def font(size, bold=False):
    stem = 'LiberationSans-Bold.ttf' if bold else 'LiberationSans-Regular.ttf'
    return ImageFont.truetype('/usr/share/fonts/truetype/liberation/' + stem, size)


def wrap(text, width, size, bold=False):
    f = font(size, bold)
    result = []
    for paragraph in str(text).split('\n'):
        line = ''
        for word in paragraph.split():
            test = (line + ' ' + word).strip()
            if f.getlength(test) > width and line:
                result.append(line)
                line = word
            else:
                line = test
        result.append(line)
    return result


def relationships(items):
    return XML + f'<Relationships xmlns="{REL}">' + ''.join(
        '<Relationship Id=%s Type=%s Target=%s%s/>' %
        (quoteattr(rid), quoteattr(kind), quoteattr(target), ' TargetMode="External"' if external else '')
        for rid, kind, target, external in items) + '</Relationships>'


def group():
    return '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'


class Slide:
    def __init__(self, deck, title, section, notes, source):
        self.deck, self.title, self.section, self.notes, self.source = deck, title, section, notes, source
        self.canvas = Image.new('RGB', (W, H), '#' + BG)
        self.draw = ImageDraw.Draw(self.canvas)
        self.xml, self.rels, self.videos, self.boxes = [], [], [], []
        self.ident = 1
        self.number = len(deck.slides) + 1
        deck.slides.append(self)
        self.rect(0, 0, W, 12, TEAL)
        self.text(section.upper(), 80, 42, 1750, 40, size=24, color=TEAL, bold=True)
        self.text(title, 80, 98, 1760, 158, size=64, bold=True)
        self.text(source, 80, 1010, 1680, 45, size=21, color=MUTED)
        self.text(f'{self.number:02d}', 1790, 1007, 70, 50, size=28, color=TEAL, bold=True)

    def _id(self):
        self.ident += 1
        return self.ident

    def _bounds(self, x, y, w, h, name):
        assert x >= 0 and y >= 0 and x + w <= W + 1 and y + h <= H + 1, (self.number, name, x, y, w, h)
        self.boxes.append(dict(type=name, x=x, y=y, w=w, h=h))

    def _transform(self, x, y, w, h):
        return f'<a:xfrm><a:off x="{round(x*EMU)}" y="{round(y*EMU)}"/><a:ext cx="{round(w*EMU)}" cy="{round(h*EMU)}"/></a:xfrm>'

    def rect(self, x, y, w, h, color=PANEL, radius=False):
        self._bounds(x, y, w, h, 'shape')
        ident = self._id()
        geom = 'roundRect' if radius else 'rect'
        self.xml.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{ident}" name="Panel {ident}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>' +
                        self._transform(x, y, w, h) + f'<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>')
        if radius:
            self.draw.rounded_rectangle((x, y, x+w, y+h), radius=20, fill='#'+color)
        else:
            self.draw.rectangle((x, y, x+w, y+h), fill='#'+color)

    def text(self, text, x, y, w, h, size=38, color=WHITE, bold=False, link=None):
        self._bounds(x, y, w, h, 'text')
        lines = wrap(text, w, size, bold)
        leading = round(size * 1.22)
        assert len(lines) * leading <= h + 1, f'Slide {self.number} text overflow: {text!r}, needs {len(lines)*leading}, has {h}'
        assert all(font(size, bold).getlength(line) <= w + 1 for line in lines), (self.number, text)
        ident = self._id()
        hyperlink = ''
        if link:
            rid = f'rId{len(self.rels)+1}'
            self.rels.append((rid, R+'/hyperlink', link, True))
            hyperlink = f'<a:hlinkClick r:id="{rid}"/>'
        paragraphs = []
        for i, line in enumerate(lines):
            paragraphs.append(f'<a:p><a:pPr><a:lnSpc><a:spcPts val="{leading*50}"/></a:lnSpc><a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="0"/></a:spcAft></a:pPr><a:r><a:rPr lang="en-US" sz="{size*50}" b="{int(bold)}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="Arial"/>{hyperlink}</a:rPr><a:t>{escape(line)}</a:t></a:r><a:endParaRPr lang="en-US" sz="{size*50}"/></a:p>')
            bbox = font(size, bold).getbbox(line or ' ')
            self.draw.text((x, y+i*leading-bbox[1]), line, font=font(size, bold), fill='#'+color)
        self.xml.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{ident}" name="Text {ident}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>' +
                        self._transform(x, y, w, h) + '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr><p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0"><a:noAutofit/></a:bodyPr><a:lstStyle/>' + ''.join(paragraphs) + '</p:txBody></p:sp>')

    def image(self, path, x, y, w, h, video=None):
        path = Path(path)
        image = Image.open(path).convert('RGB')
        scale = min(w/image.width, h/image.height)
        iw, ih = round(image.width*scale), round(image.height*scale)
        x, y = x+(w-iw)//2, y+(h-ih)//2
        self._bounds(x, y, iw, ih, 'video' if video else 'image')
        name = self.deck.add_image(image)
        rid = f'rId{len(self.rels)+1}'
        self.rels.append((rid, R+'/image', '../media/'+name, False))
        ident = self._id()
        click, nvmedia = '', ''
        if video:
            vidname = self.deck.add_video(Path(video))
            vrid = f'rId{len(self.rels)+1}'
            self.rels.append((vrid, R+'/video', '../media/'+vidname, False))
            mrid = f'rId{len(self.rels)+1}'
            self.rels.append((mrid, 'http://schemas.microsoft.com/office/2007/relationships/media', '../media/'+vidname, False))
            click = '<a:hlinkClick r:id="" action="ppaction://media"/>'
            nvmedia = f'<a:videoFile r:link="{vrid}"/><p:extLst><p:ext uri="{{DAA4B4D4-6D71-4841-9C94-3DE7FCFB9230}}"><p14:media xmlns:p14="http://schemas.microsoft.com/office/powerpoint/2010/main" r:embed="{mrid}"/></p:ext></p:extLst>'
            self.videos.append((ident, str(video)))
        self.xml.append(f'<p:pic><p:nvPicPr><p:cNvPr id="{ident}" name="{name}">{click}</p:cNvPr><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr>{nvmedia}</p:nvPr></p:nvPicPr><p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr>' + self._transform(x, y, iw, ih) + '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')
        self.canvas.paste(image.resize((iw, ih), Image.Resampling.LANCZOS), (x, y))

    def card(self, x, y, w, title, body, value=None, color=TEAL, h=620):
        self.rect(x, y, w, h, PANEL, True)
        self.text(title, x+28, y+28, w-56, 100, size=34, bold=True, color=color)
        if value:
            self.text(value, x+28, y+140, w-56, 150, size=104, bold=True, color=WHITE)
            self.text(body, x+28, y+320, w-56, h-350, size=34, color=MUTED)
        else:
            self.text(body, x+28, y+152, w-56, h-180, size=36, color=WHITE)

    def table(self, rows, x=80, y=260, widths=(700, 500, 500), row_h=100, size=34):
        for i, row in enumerate(rows):
            self.rect(x, y+i*row_h, sum(widths), row_h-4, PANEL if i else '20364E')
            px = x
            for j, cell in enumerate(row):
                self.text(str(cell), px+20, y+i*row_h+20, widths[j]-40, row_h-22, size=size,
                          color=TEAL if i == 0 else WHITE, bold=i == 0)
                px += widths[j]

    def arrow(self, x, y, w=60, h=25):
        ident = self._id()
        self.xml.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{ident}" name="Arrow {ident}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>'+self._transform(x,y,w,h)+f'<a:prstGeom prst="rightArrow"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{TEAL}"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>')
        self.draw.polygon([(x,y+h*.25),(x+w*.65,y+h*.25),(x+w*.65,y),(x+w,y+h*.5),(x+w*.65,y+h),(x+w*.65,y+h*.75),(x,y+h*.75)],fill='#'+TEAL)

    def xml_bytes(self):
        timing = ''
        if self.videos:
            children = ''.join(f'<p:video><p:cMediaNode vol="80000"><p:cTn id="{i+2}" fill="hold" display="0"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="{shape}"/></p:tgtEl></p:cMediaNode></p:video>' for i,(shape,_) in enumerate(self.videos))
            timing = '<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'+children+'</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'
        return XML+f'<p:sld {NS}><p:cSld name={quoteattr(self.title)}><p:bg><p:bgPr><a:solidFill><a:srgbClr val="{BG}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg><p:spTree>'+group()+''.join(self.xml)+'</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>'+timing+'</p:sld>'


class Deck:
    def __init__(self):
        self.slides, self.media, self.index = [], {}, {}

    def add_image(self, image):
        b = io.BytesIO(); image.save(b, format='PNG')
        return self._media(b.getvalue(), 'png')

    def add_video(self, path):
        return self._media(path.read_bytes(), 'mp4')

    def _media(self, data, ext):
        sha = hashlib.sha256(data).hexdigest()
        if sha not in self.index:
            name = f'asset-{len(self.media)+1:03d}.{ext}'
            self.media[name] = data; self.index[sha] = name
        return self.index[sha]

    def write(self, path):
        n = len(self.slides)
        parts = {}
        types = [('rels','application/vnd.openxmlformats-package.relationships+xml'),('xml','application/xml'),('png','image/png'),('mp4','video/mp4')]
        overrides = {'/ppt/presentation.xml':'application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml',
                     '/ppt/slideMasters/slideMaster1.xml':'application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml',
                     '/ppt/slideLayouts/slideLayout1.xml':'application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml',
                     '/ppt/notesMasters/notesMaster1.xml':'application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml',
                     '/ppt/theme/theme1.xml':'application/vnd.openxmlformats-officedocument.theme+xml',
                     '/docProps/core.xml':'application/vnd.openxmlformats-package.core-properties+xml',
                     '/docProps/app.xml':'application/vnd.openxmlformats-officedocument.extended-properties+xml'}
        for i in range(1,n+1):
            overrides[f'/ppt/slides/slide{i}.xml']='application/vnd.openxmlformats-officedocument.presentationml.slide+xml'
            overrides[f'/ppt/notesSlides/notesSlide{i}.xml']='application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml'
        parts['[Content_Types].xml']=XML+'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'+''.join(f'<Default Extension="{e}" ContentType="{t}"/>' for e,t in types)+''.join(f'<Override PartName="{e}" ContentType="{t}"/>' for e,t in overrides.items())+'</Types>'
        parts['_rels/.rels']=relationships([('rId1',R+'/officeDocument','ppt/presentation.xml',False),('rId2','http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties','docProps/core.xml',False),('rId3',R+'/extended-properties','docProps/app.xml',False)])
        parts['docProps/core.xml']=XML+'<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>SpatialSense | Engineering review</dc:title><dc:creator>SpatialSense project</dc:creator><dc:description>Evidence through 2026-10-15. Simulation prototype; hardware acceptance pending.</dc:description></cp:coreProperties>'
        parts['docProps/app.xml']=XML+f'<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>SpatialSense local presentation builder</Application><PresentationFormat>Widescreen</PresentationFormat><Slides>{n}</Slides><Notes>{n}</Notes></Properties>'
        ids=''.join(f'<p:sldId id="{255+i}" r:id="rId{i+2}"/>' for i in range(1,n+1))
        parts['ppt/presentation.xml']=XML+f'<p:presentation {NS}><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst><p:sldIdLst>{ids}</p:sldIdLst><p:sldSz cx="12192000" cy="6858000" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle/></p:presentation>'
        parts['ppt/_rels/presentation.xml.rels']=relationships([('rId1',R+'/slideMaster','slideMasters/slideMaster1.xml',False),('rId2',R+'/notesMaster','notesMasters/notesMaster1.xml',False)]+[(f'rId{i+2}',R+'/slide',f'slides/slide{i}.xml',False) for i in range(1,n+1)])
        cmap='<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        parts['ppt/slideMasters/slideMaster1.xml']=XML+f'<p:sldMaster {NS}><p:cSld><p:spTree>{group()}</p:spTree></p:cSld>{cmap}<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>'
        parts['ppt/slideMasters/_rels/slideMaster1.xml.rels']=relationships([('rId1',R+'/slideLayout','../slideLayouts/slideLayout1.xml',False),('rId2',R+'/theme','../theme/theme1.xml',False)])
        parts['ppt/slideLayouts/slideLayout1.xml']=XML+f'<p:sldLayout {NS} type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{group()}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'
        parts['ppt/slideLayouts/_rels/slideLayout1.xml.rels']=relationships([('rId1',R+'/slideMaster','../slideMasters/slideMaster1.xml',False)])
        parts['ppt/notesMasters/notesMaster1.xml']=XML+f'<p:notesMaster {NS}><p:cSld><p:spTree>{group()}</p:spTree></p:cSld>{cmap}<p:notesStyle/></p:notesMaster>'
        parts['ppt/notesMasters/_rels/notesMaster1.xml.rels']=relationships([('rId1',R+'/theme','../theme/theme1.xml',False)])
        colors=[('dk1',BG),('lt1',WHITE),('dk2',PANEL),('lt2','E2E8F0'),('accent1',TEAL),('accent2',AMBER),('accent3',PINK),('accent4','60A5FA'),('accent5','A78BFA'),('accent6','F87171'),('hlink',TEAL),('folHlink',PINK)]
        theme_colors=''.join(f'<a:{name}><a:srgbClr val="{color}"/></a:{name}>' for name,color in colors)
        fill='<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
        line='<a:ln w="9525">'+fill+'<a:prstDash val="solid"/></a:ln>'
        parts['ppt/theme/theme1.xml']=XML+f'<a:theme xmlns:a="{A}" name="SpatialSense"><a:themeElements><a:clrScheme name="SpatialSense">{theme_colors}</a:clrScheme><a:fontScheme name="Arial"><a:majorFont><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Arial"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme><a:fmtScheme name="SpatialSense"><a:fillStyleLst>{fill*3}</a:fillStyleLst><a:lnStyleLst>{line*3}</a:lnStyleLst><a:effectStyleLst>'+('<a:effectStyle><a:effectLst/></a:effectStyle>'*3)+f'</a:effectStyleLst><a:bgFillStyleLst>{fill*3}</a:bgFillStyleLst></a:fmtScheme></a:themeElements><a:objectDefaults/><a:extraClrSchemeLst/></a:theme>'
        for i,s in enumerate(self.slides,1):
            parts[f'ppt/slides/slide{i}.xml']=s.xml_bytes()
            rels=s.rels+[(f'rId{len(s.rels)+1}',R+'/slideLayout','../slideLayouts/slideLayout1.xml',False),(f'rId{len(s.rels)+2}',R+'/notesSlide',f'../notesSlides/notesSlide{i}.xml',False)]
            parts[f'ppt/slides/_rels/slide{i}.xml.rels']=relationships(rels)
            notes='\n'.join([s.title,s.notes,'Sources: '+s.source])
            body=''.join('<a:p><a:r><a:rPr lang="en-US" sz="1200"/><a:t>'+escape(p)+'</a:t></a:r></a:p>' for p in notes.split('\n'))
            parts[f'ppt/notesSlides/notesSlide{i}.xml']=XML+f'<p:notes {NS}><p:cSld><p:spTree>{group()}<p:sp><p:nvSpPr><p:cNvPr id="2" name="Speaker notes"/><p:cNvSpPr txBox="1"/><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{body}</p:txBody></p:sp></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>'
            parts[f'ppt/notesSlides/_rels/notesSlide{i}.xml.rels']=relationships([('rId1',R+'/notesMaster','../notesMasters/notesMaster1.xml',False),('rId2',R+'/slide',f'../slides/slide{i}.xml',False)])
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for name,data in parts.items():
                ET.fromstring(data)
                z.writestr(name,data)
            for name,data in self.media.items():z.writestr('ppt/media/'+name,data)


def validate(path):
    """Check package XML, relationship resolution, notes, timing and editable text."""
    import posixpath
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        names=set(z.namelist());slides=[n for n in names if n.startswith('ppt/slides/slide') and n.endswith('.xml')]
        notes=[n for n in names if n.startswith('ppt/notesSlides/notesSlide') and n.endswith('.xml')]
        assert len(slides)==len(notes)>0
        for name in names:
            if name.endswith(('.xml','.rels')):ET.fromstring(z.read(name))
            if name.endswith('.rels'):
                root=ET.fromstring(z.read(name))
                base='' if name=='_rels/.rels' else name.rsplit('/_rels/',1)[0]
                ids=set()
                for rel in root:
                    assert rel.get('Id') not in ids;ids.add(rel.get('Id'))
                    if rel.get('TargetMode')!='External':
                        target=posixpath.normpath(posixpath.join(base,rel.get('Target')))
                        assert target in names,(name,target)
        texts=sum(len(ET.fromstring(z.read(n)).findall('.//{'+A+'}t')) for n in slides)
        videos=sum(len(ET.fromstring(z.read(n)).findall('.//{'+P+'}video')) for n in slides)
        assert texts>len(slides)*3
        return dict(slides=len(slides),notes=len(notes),editable_text_runs=texts,
                    embedded_video_shapes=videos,media_parts=len([n for n in names if n.startswith('ppt/media/')]),
                    all_xml_parses=True,all_internal_relationships_resolve=True,zip_integrity=True)
