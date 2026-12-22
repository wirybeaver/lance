/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.lance.index.scalar;

/** Document boundaries for JSON inverted indices. */
public enum JsonTokenizerMode {
  /** Index each source row as a single document (the default). */
  SINGLE_DOCUMENT("single_document"),
  /** Index array elements as independently searchable sub-documents. */
  FLATTENED_SUB_DOCS("flattened_sub_docs");

  private final String rustValue;

  JsonTokenizerMode(String rustValue) {
    this.rustValue = rustValue;
  }

  String toRustString() {
    return rustValue;
  }
}
