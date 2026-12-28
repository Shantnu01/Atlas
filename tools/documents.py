import sys
from pathlib import Path
import pymupdf
from openpyxl import load_workbook
from zipfile import BadZipFile
from openpyxl.utils.exceptions import InvalidFileException
from pptx import Presentation
from uuid import uuid4

import zipfile
import shutil


from langchain.tools import tool
import pandas as pd
import json
from docx import Document

try:
  from utils.logger import logger
  from utils.errors import tool_error
except ModuleNotFoundError:
  sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
  from utils.logger import logger
  from utils.errors import tool_error

ATTACHMENTS_DIR = (Path(__file__).resolve().parent.parent / "attachments").resolve()

def validate_path(file_path:str,extension:str)->Path:
  path = (ATTACHMENTS_DIR/file_path).resolve()

  if not path.is_relative_to(ATTACHMENTS_DIR):
    raise ValueError("Access outside attachments is prohibitted")

  if path.suffix.lower() != extension:
    raise ValueError(f"Expected {extension} file.")

  if not path.is_file():
    raise FileNotFoundError("File not found")

  return path


@tool
def read_pdf(file_path : str) ->dict:
  """Extract text and page numbers from an attached PDF."""
  logger.info("read_pdf called: %s", file_path)

  try:
    path = validate_path(file_path,".pdf")

    with pymupdf.open(path) as document:
      pages = [
        {
          "pages": index+1,
          "content":page.get_text("text")

        }
        for index,page in enumerate(document)
      ]

      return {
        "filename":path.name,
        "total_pages":len(document),
        "pages":pages
      }

  except (ValueError,OSError,RuntimeError) as exc:
    return tool_error("read_pdf", type(exc).__name__, str(exc))




@tool
def read_excel(file_path: str) -> dict:
    """Extract Excel sheets, cell values, formulas and formatting."""
    logger.info("read_excel called: %s", file_path)

    try:
        path = validate_path(file_path, ".xlsx")

        workbook = load_workbook(path, data_only=True)

        try:
            sheets = {}

            for sheet in workbook.worksheets:
                cells = []

                for row in sheet.iter_rows():
                    for cell in row:
                        if cell.value is None:
                            continue

                        cells.append({
                            "coordinate": cell.coordinate,
                            "value": cell.value,
                            "bold": cell.font.bold,
                            "fill_color": (
                                cell.fill.fgColor.rgb
                                if cell.fill.fgColor.type == "rgb"
                                else None
                            ),
                            "number_format": cell.number_format
                        })

                sheets[sheet.title] = {
                    "rows": sheet.max_row,
                    "columns": sheet.max_column,
                    "merged_cells": [
                        str(r) for r in sheet.merged_cells.ranges
                    ],
                    "cells": cells
                }

            return {
                "filename": path.name,
                "sheets": sheets
            }

        finally:
            workbook.close()

    except (ValueError, OSError, BadZipFile,
            InvalidFileException) as exc:
        return tool_error("read_excel", type(exc).__name__, str(exc))

@tool
def read_csv(file_path:str)->dict:
   """Read an attached CSV file and extract its data and structure."""
   logger.info("read_csv called: %s", file_path)
   try:
      path =validate_path(file_path,".csv")

      df = pd.read_csv(path)

      return {
         "filename":path.name,
         "rows":df.shape[0],
         "columns":df.columns.tolist(),
         "data_types":df.dtypes.astype(str).to_dict(),
         "missing_values":df.isna().sum().to_dict(),
         "data":json.loads(
            df.head(100).to_json(orient = "records")
         )
      }
   except (ValueError,OSError,pd.errors.ParserError) as exc:
      return tool_error("read_csv", type(exc).__name__, str(exc))

@tool
def read_text(file_path:str)->dict:
 """Read content from an attached text or code file."""
 logger.info("read_text called: %s", file_path)
 try:
        ext = Path(file_path).suffix.lower()
        if ext not in {".txt", ".py", ".md", ".json", ".log"}:
            raise ValueError(f"Expected text/code file, got {ext}.")
        path = validate_path(file_path, ext)

        content = path.read_text(encoding="utf-8")

        return {
            "filename": path.name,
            "total_characters": len(content),
            "total_lines": len(content.splitlines()),
            "content": content[:30000],
            "truncated": len(content) > 30000
        }

 except (ValueError, OSError) as exc:
            return tool_error("read_text", type(exc).__name__, str(exc))

@tool

def read_docx(file_path: str) -> dict:
    """Extract text and tables from a Word document."""
    logger.info("read_docx called: %s", file_path)

    try:
        path = validate_path(file_path, ".docx")
        doc = Document(path)

        return {
            "filename": path.name,
            "content": "\n".join(p.text for p in doc.paragraphs),
            "tables": [
                [[cell.text for cell in row.cells] for row in table.rows]
                for table in doc.tables
            ]
        }

    except Exception as exc:
        return tool_error("read_docx", type(exc).__name__, str(exc))


@tool
def read_pptx(file_path: str) -> dict:
    """Extract text and tables from a PowerPoint presentation."""
    logger.info("read_pptx called: %s", file_path)

    try:
        path = validate_path(file_path, ".pptx")
        presentation = Presentation(path)

        slides = []

        for index, slide in enumerate(presentation.slides):
            texts = []
            tables = []

            for shape in slide.shapes:
                if shape.has_text_frame:
                    texts.append(shape.text)

                if shape.has_table:
                    tables.append([
                        [cell.text for cell in row.cells]
                        for row in shape.table.rows
                    ])

            slides.append({
                "slide": index + 1,
                "content": "\n".join(texts),
                "tables": tables
            })

        return {
            "filename": path.name,
            "total_slides": len(presentation.slides),
            "slides": slides
        }

    except Exception as exc:
        return tool_error("read_pptx", type(exc).__name__, str(exc))


@tool
def extract_zip(file_path:str)->dict:
    """Safely extracts ZIP attachments and return extracted file paths."""
    logger.info("extract_zip called: %s", file_path)

    output_dir = None

    try:
        path = validate_path(file_path,".zip")

        output_dir = ATTACHMENTS_DIR / f"{path.stem}_{uuid4().hex}"
        output_dir.mkdir()

        with zipfile.ZipFile(path,"r") as archive:
            members = archive.infolist()

            if len(members) > 1000:
                raise ValueError("Too many files in archive")
            
            if sum(m.file_size for m in members)> 100*1024*1024:
                raise ValueError("Archive exceeds extraction limit")

            files=[]

            for member in members:
                target =(output_dir/member.filename).resolve()

                if not target.is_relative_to(output_dir) :   
                    raise ValueError("Unsafe archive path")

                if  member.is_dir() :
                    target.mkdir(parents=True,exist_ok=True)
                    continue

                target.parent.mkdir(parents=True,exist_ok=True)

                with archive.open(member) as source:
                    with target.open("xb") as destination:
                        shutil.copyfileobj(source,destination)
                files.append(
                    target.relative_to(ATTACHMENTS_DIR).as_posix()
                )
        return {
          "filename":path.name,
          "total_files":len(files),
          "files":files
        }
    except Exception as exc:
      if  output_dir is not None:
         shutil.rmtree(output_dir,ignore_errors=True)
      return tool_error("extract_zip", type(exc).__name__, str(exc))


            
DOCUMENT_TOOLS = [
    read_pdf,
    read_excel,
    read_csv,
    read_text,
    read_docx,
    read_pptx,
    extract_zip
]


